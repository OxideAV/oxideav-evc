//! EVC dequantization / scaling process (ISO/IEC 23094-1 §8.7.3 +
//! §8.7.2 final renormalisation).
//!
//! The scaled transform coefficient `d[x][y]` is computed from
//! the bitstream's `TransCoeffLevel[x][y]` per eq. 1059, then the
//! cascaded inverse-transform output is renormalised per eq. 1055 with
//! the bit-depth-driven `bdShift`.

use oxideav_core::{Error, Result};

use crate::transform::InverseTransform;

/// `levelScale` — §8.7.3, the `sps_iqt_flag == 0` list.
pub const LEVEL_SCALE_BASELINE: [i32; 6] = [40, 45, 51, 57, 64, 71];

/// `levelScale` — §8.7.3, the `sps_iqt_flag == 1` list (the improved
/// quantization swaps the trailing 71 for 72).
pub const LEVEL_SCALE_IQT: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// With the 64-normalized transforms, §8.7.3 requires four more
/// fractional bits than the printed eq. 1059 supplies. Without this
/// factor even a DC-only block is sixteen times too faint. This gives
/// the effective shift BitDepth + log2(size) - 9 for square blocks and
/// keeps the unsigned rounding shift positive for 2×2 at 8 bits.
pub(crate) const COEFFICIENT_SCALE: i32 = 16;

/// §8.7.1 eq. 1043 — `Qp′Y = QpY + QpBdOffsetY` with
/// `QpBdOffsetY = 6 * (BitDepthY − 8)`: the luma quantization parameter
/// the §8.7.2 scaling consumes (eq. 1050).
pub fn qp_prime_y(qp_y: i32, bit_depth_luma: u32) -> i32 {
    qp_y + 6 * (bit_depth_luma as i32 - 8)
}

/// §8.7.1 eqs. 1044-1049 — the chroma quantization parameter `Qp′C` the
/// §8.7.2 scaling consumes (eqs. 1051/1052): `qPi = Clip3(−QpBdOffsetC,
/// 57, QpY + slice_c*_qp_offset)` mapped through `ChromaQpTable` (the
/// spec-page-67 default Table 5 / Table 6 selected by `sps_iqt_flag` for
/// 4:2:0 with `chroma_qp_table_present_flag == 0`) plus `QpBdOffsetC`.
pub fn qp_prime_c(
    qp_y: i32,
    chroma_qp_offset: i32,
    bit_depth_chroma: u32,
    sps_iqt_flag: bool,
) -> i32 {
    qp_prime_c_with_table(qp_y, chroma_qp_offset, bit_depth_chroma, sps_iqt_flag, None)
}

pub(crate) fn qp_prime_c_with_table(
    qp_y: i32,
    chroma_qp_offset: i32,
    bit_depth_chroma: u32,
    sps_iqt_flag: bool,
    table: Option<&crate::dra::ChromaQpTableEntry>,
) -> i32 {
    let qp_bd_offset_c = 6 * (bit_depth_chroma as i32 - 8);
    let qpi = (qp_y + chroma_qp_offset).clamp(-qp_bd_offset_c, 57);
    let qp_c = if let Some(t) = table {
        t.lookup(qpi)
    } else if sps_iqt_flag {
        crate::dra::table6_qp_c(qpi)
    } else {
        crate::dra::table5_qp_c(qpi)
    };
    qp_c + qp_bd_offset_c
}

/// Compute `bdShift` for the scaling process (eq. 1056 / 1057).
/// `pub(crate)` so the encoder-side quantizer (`crate::quant_enc`)
/// inverts the exact scale the decoder applies.
pub(crate) fn scaling_bd_shift(n_tb_w: usize, n_tb_h: usize, bit_depth: u32) -> u32 {
    let log2_w = (n_tb_w as u32).trailing_zeros();
    let log2_h = (n_tb_h as u32).trailing_zeros();
    let logsum = log2_w + log2_h;
    bit_depth + ((logsum & 1) * 8 + logsum / 2) - 5
}

/// Compute `rectNorm` per eq. 1058. Returns 181 if `(log2W + log2H)` is
/// odd, else 1. `pub(crate)` for the encoder-side quantizer.
pub(crate) fn rect_norm(n_tb_w: usize, n_tb_h: usize) -> i32 {
    let log2_w = (n_tb_w as u32).trailing_zeros();
    let log2_h = (n_tb_h as u32).trailing_zeros();
    if (log2_w + log2_h) & 1 == 1 { 181 } else { 1 }
}

/// Scaling + transformation + final renorm per §8.7.2.
///
/// `levels` is the per-position `TransCoeffLevel[x][y]` array (length
/// `n_tb_w * n_tb_h`, row-major) and `dst` receives the
/// renormalised residual samples `r[x][y]` in the same shape.
///
/// `qp` is the unsigned Qp' per eq. 1043 / 1048 / 1049 (i.e. the
/// `bit-depth offset` is already added — for 8-bit, `QpBdOffsetY = 0` so
/// `Qp'Y = QpY`). `bit_depth` is the relevant component bit depth (8 for
/// luma in round 3).
pub fn scale_and_inverse_transform(
    levels: &[i32],
    dst: &mut [i32],
    n_tb_w: usize,
    n_tb_h: usize,
    qp: i32,
    bit_depth: u32,
    sps_iqt_flag: bool,
) -> Result<()> {
    // trType 0/0 → the plain §8.7.4.3 DCT-II path.
    scale_and_inverse_transform_typed(
        levels,
        dst,
        n_tb_w,
        n_tb_h,
        qp,
        bit_depth,
        0,
        0,
        sps_iqt_flag,
    )
}

/// §8.7 scaling + **ATS-selected** inverse transform (§7.3.8.5 / Table 30):
/// like [`scale_and_inverse_transform`] but the step-2 inverse transform
/// selects the per-direction kernel `(tr_type_hor, tr_type_ver)` per
/// §8.7.4.2. With `(0, 0)` it is byte-for-byte the DCT-II path;
/// `(1, ·)`/`(2, ·)` engage DST-VII / DCT-VIII on the luma block an
/// `ats_cu_intra_flag == 1` (or `ats_cu_inter_flag == 1`) CU selects.
#[allow(clippy::too_many_arguments)]
pub fn scale_and_inverse_transform_ats(
    levels: &[i32],
    dst: &mut [i32],
    n_tb_w: usize,
    n_tb_h: usize,
    qp: i32,
    bit_depth: u32,
    tr_type_hor: u32,
    tr_type_ver: u32,
    sps_iqt_flag: bool,
) -> Result<()> {
    scale_and_inverse_transform_typed(
        levels,
        dst,
        n_tb_w,
        n_tb_h,
        qp,
        bit_depth,
        tr_type_hor,
        tr_type_ver,
        sps_iqt_flag,
    )
}

/// Shared §8.7 scale (eq. 1059) → inverse transform (eq. 1062) → final
/// renorm (eq. 1055) core. `tr_type_hor`/`tr_type_ver == 0` routes the
/// step-2 transform through the plain DCT-II [`inverse_transform`]; any
/// non-zero type routes through [`inverse_transform_ats`].
#[allow(clippy::too_many_arguments)]
fn scale_and_inverse_transform_typed(
    levels: &[i32],
    dst: &mut [i32],
    n_tb_w: usize,
    n_tb_h: usize,
    qp: i32,
    bit_depth: u32,
    tr_type_hor: u32,
    tr_type_ver: u32,
    sps_iqt_flag: bool,
) -> Result<()> {
    if levels.len() != dst.len() {
        return Err(Error::invalid("evc dequant: length mismatch"));
    }
    if !(8..=16).contains(&bit_depth) {
        return Err(Error::invalid(
            "evc dequant: expected an 8 to 16 bit component",
        ));
    }
    let transform = InverseTransform::new(dst.len(), n_tb_w, n_tb_h, tr_type_hor, tr_type_ver)?;
    // qP is Qp′ (eqs. 1050-1052): QpY/QpC plus the bit-depth offset
    // 6 * (BitDepth − 8), so the legal ceiling grows with depth
    // (51 + 48 at the §7.4.3.1 16-bit maximum).
    if !(0..=99).contains(&qp) {
        return Err(Error::invalid(format!(
            "evc dequant: qP {qp} out of range [0,99]"
        )));
    }
    // Step 1: scaling per §8.7.3 eq. 1059.
    let bd_shift = scaling_bd_shift(n_tb_w, n_tb_h, bit_depth);
    let rect = rect_norm(n_tb_w, n_tb_h);
    let level_scale = if sps_iqt_flag {
        LEVEL_SCALE_IQT[(qp % 6) as usize]
    } else {
        LEVEL_SCALE_BASELINE[(qp % 6) as usize]
    };
    let level_scale = level_scale * COEFFICIENT_SCALE;
    let level_shift = qp / 6;
    let one_shl = 1i32 << (bd_shift - 1);
    for (out, &lvl) in dst.iter_mut().zip(levels) {
        // (TransCoeffLevel * levelScale[qP%6]) << (qP/6) * rectNorm
        // + (1 << (bdShift - 1))) >> bdShift, clipped to [-32768, 32767].
        let raw = ((lvl as i64) * (level_scale as i64)) << level_shift;
        let v = (raw * (rect as i64) + (one_shl as i64)) >> bd_shift;
        let clipped = v.clamp(-32768, 32767) as i32;
        *out = clipped;
    }
    // Step 2: inverse transform (cascaded 1-D matrix mul, eq. 1062;
    // the §8.7.4.1 step-2 eq. 1060/1061 intermediate rides inside).
    transform.apply(dst, sps_iqt_flag);
    // Step 3: final renormalisation per eq. 1055 with the §8.7.2 step-3
    // bdShift — eq. 1053 (`(20 − BitDepth) + 7`) under
    // `sps_iqt_flag == 0`, eq. 1054 (`20 − BitDepth`) under `== 1` (the
    // 7-bit renorm already happened at the eq. 1060 intermediate).
    let bd_shift_post = if sps_iqt_flag {
        20 - bit_depth
    } else {
        (20 - bit_depth) + 7
    };
    let one_shl_post = 1i32 << (bd_shift_post - 1);
    for out in dst.iter_mut() {
        *out = ((i64::from(*out) + i64::from(one_shl_post)) >> bd_shift_post) as i32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_transforms_preserve_the_destination() {
        for (w, h, depth, kind) in [
            (usize::MAX, 4, 8, 0),
            (2, 8, 8, 1),
            (4, 4, 16, 3),
            (4, 4, 7, 0),
            (4, 4, 17, 0),
            (8, 8, 10, 0),
        ] {
            let mut dst = [15; 16];
            let got = scale_and_inverse_transform_typed(
                &[17; 16], &mut dst, w, h, 18, depth, kind, 0, true,
            );
            assert!(got.is_err());
            assert_eq!(dst, [15; 16]);
        }
    }

    #[test]
    fn baseline_chroma_steps_match_conformance_quantizers() {
        for (luma, chroma) in [
            (29, 29),
            (31, 29),
            (32, 30),
            (34, 32),
            (36, 33),
            (39, 34),
            (41, 35),
        ] {
            assert_eq!(qp_prime_c(luma, 0, 10, false), chroma + 12);
        }
        assert_eq!(qp_prime_c(34, 0, 10, true), 45);
    }

    #[test]
    fn dc_coefficient_reconstructs_flat_residual() {
        // QP 24 gives a step of 10. One 4×4 DC basis sample is 1/4,
        // so four levels must add 10 at every sample position.
        for iqt in [false, true] {
            for (depth, qp, value) in [(8, 24, 10), (10, 36, 40)] {
                let mut levels = [0; 16];
                levels[0] = 4;
                let mut residual = [0; 16];
                scale_and_inverse_transform(&levels, &mut residual, 4, 4, qp, depth, iqt).unwrap();
                assert_eq!(residual, [value; 16]);
            }
        }
    }

    #[test]
    fn zero_levels_produce_zero_residuals() {
        let levels = vec![0i32; 16];
        let mut dst = vec![0i32; 16];
        scale_and_inverse_transform(&levels, &mut dst, 4, 4, 22, 8, false).unwrap();
        assert!(dst.iter().all(|&v| v == 0));
    }

    /// `bdShift` per eq. 1056 with bit_depth = 8:
    /// 4×4: log2W+log2H = 4 → even → bdShift = 8 + 0*8 + 2 - 5 = 5
    /// 8×8: 6 → even → 8 + 0 + 3 - 5 = 6
    /// 16×16: 8 → even → 8 + 0 + 4 - 5 = 7
    /// 32×32: 10 → even → 8 + 0 + 5 - 5 = 8
    /// 4×8: 5 → odd → 8 + 8 + 2 - 5 = 13
    #[test]
    fn scaling_bd_shift_values() {
        assert_eq!(scaling_bd_shift(4, 4, 8), 5);
        assert_eq!(scaling_bd_shift(8, 8, 8), 6);
        assert_eq!(scaling_bd_shift(16, 16, 8), 7);
        assert_eq!(scaling_bd_shift(32, 32, 8), 8);
        assert_eq!(scaling_bd_shift(4, 8, 8), 13);
    }

    /// `rect_norm` per eq. 1058: 181 when (log2W + log2H) is odd, else 1.
    #[test]
    fn rect_norm_values() {
        assert_eq!(rect_norm(4, 4), 1);
        assert_eq!(rect_norm(8, 8), 1);
        assert_eq!(rect_norm(4, 8), 181);
        assert_eq!(rect_norm(8, 4), 181);
    }

    /// QP out of range surfaces as Invalid.
    #[test]
    fn rejects_out_of_range_qp() {
        let levels = vec![0i32; 16];
        let mut dst = vec![0i32; 16];
        let err = scale_and_inverse_transform(&levels, &mut dst, 4, 4, 100, 8, false).unwrap_err();
        assert!(format!("{err}").contains("qP"));
    }

    /// Length mismatch produces Invalid.
    #[test]
    fn rejects_length_mismatch() {
        let levels = vec![0i32; 15];
        let mut dst = vec![0i32; 16];
        let err = scale_and_inverse_transform(&levels, &mut dst, 4, 4, 22, 8, false).unwrap_err();
        assert!(format!("{err}").contains("length"));
    }
}
