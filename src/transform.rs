//! EVC inverse transform (ISO/IEC 23094-1 §8.7.4).
//!
//! The baseline DCT-II covers 2 through 64 samples per axis. Main
//! profile ATS also provides DST-VII and DCT-VIII for 4 through 32.
//! The vertical pass runs first. IQT rounds and clips these intermediates
//! before the horizontal pass. Final scaling lives in [`crate::dequant`].

use oxideav_core::{Error, Result};

/// Apply the EVC two-stage inverse transform to an `(nTbW)x(nTbH)`
/// array of scaled coefficients in `coeffs` (row-major). `coeffs` is
/// overwritten with the residual sample array.
///
/// `sps_iqt_flag` selects the §8.7.4.1 step-2 intermediate: under the
/// improved quantization/transform (eq. 1060) the vertical-stage output
/// is renormalised `Clip3(−32768, 32767, (e + 64) >> 7)` before the
/// horizontal stage; under `== 0` (eq. 1061) it passes through.
///
/// Both dimensions must be powers of two in `{2, 4, 8, 16, 32, 64}`.
pub fn inverse_transform(
    coeffs: &mut [i32],
    n_tb_w: usize,
    n_tb_h: usize,
    sps_iqt_flag: bool,
) -> Result<()> {
    inverse_transform_ats(coeffs, n_tb_w, n_tb_h, 0, 0, sps_iqt_flag)
}

fn is_supported_size(n: usize) -> bool {
    matches!(n, 2 | 4 | 8 | 16 | 32 | 64)
}

/// §8.7.4.1 ATS-intra inverse transform: like [`inverse_transform`] but
/// each 1-D stage selects its kernel by transform type
/// (`tr_type_ver` for the column stage, `tr_type_hor` for the row stage),
/// per §8.7.4.2. `trType ∈ {0 = DCT-II, 1 = DST-VII, 2 = DCT-VIII}`. The
/// non-DCT-II kernels (DST-VII / DCT-VIII) are defined for `nTbS ∈ {4, 8,
/// 16, 32}`; the §7.3.8.5 presence predicate already constrains an
/// ATS-intra luma TB to `log2 <= 5` (`nTbS <= 32`).
///
/// chroma always passes `trType = 0` (§8.7.4.1: "trType set equal to … if
/// cIdx is equal to 0, otherwise 0"), so chroma callers use the plain
/// [`inverse_transform`].
pub fn inverse_transform_ats(
    coeffs: &mut [i32],
    n_tb_w: usize,
    n_tb_h: usize,
    tr_type_hor: u32,
    tr_type_ver: u32,
    sps_iqt_flag: bool,
) -> Result<()> {
    let plan = InverseTransform::new(coeffs.len(), n_tb_w, n_tb_h, tr_type_hor, tr_type_ver)?;
    plan.apply(coeffs, sps_iqt_flag);
    Ok(())
}

/// Validate both axes before changing any output, including for an all-zero block.
pub(crate) struct InverseTransform {
    width: usize,
    height: usize,
    vertical: &'static [i16],
    horizontal: &'static [i16],
    dct: bool,
}

impl InverseTransform {
    pub(crate) fn new(len: usize, width: usize, height: usize, hor: u32, ver: u32) -> Result<Self> {
        if !is_supported_size(width) || !is_supported_size(height) {
            return Err(Error::unsupported(format!(
                "evc inverse_transform: nTbS ∈ {{2,4,8,16,32,64}}; got {width}x{height}"
            )));
        }
        if len != width * height {
            return Err(Error::invalid(format!(
                "evc inverse_transform: buffer len {len} != {width}*{height}"
            )));
        }
        Ok(Self {
            width,
            height,
            vertical: trans_matrix_typed(height, ver)?,
            horizontal: trans_matrix_typed(width, hor)?,
            dct: hor == 0 && ver == 0,
        })
    }

    pub(crate) fn apply(&self, block: &mut [i32], iqt: bool) {
        debug_assert_eq!(block.len(), self.width * self.height);
        // The first DCT-II basis is 64 at every position. The other
        // transforms have no constant basis, even for a single coefficient.
        if self.dct && block[1..].iter().all(|&v| v == 0) {
            let dc = block[0].wrapping_mul(64);
            let mid = if iqt { renormalize(dc) } else { dc };
            block.fill(mid.wrapping_mul(64));
            return;
        }
        stage::<true>(block, self.vertical, self.height, iqt);
        stage::<false>(block, self.horizontal, self.width, false);
    }
}

// §8.7.4.1 eq. 1060. The public transform also accepts full-width i32s.
fn renormalize(x: i32) -> i32 {
    ((i64::from(x) + 64) >> 7).clamp(-32768, 32767) as i32
}

fn stage<const VERTICAL: bool>(block: &mut [i32], matrix: &[i16], n: usize, iqt: bool) {
    match n {
        2 => lines::<2, VERTICAL>(block, matrix, iqt),
        4 => lines::<4, VERTICAL>(block, matrix, iqt),
        8 => lines::<8, VERTICAL>(block, matrix, iqt),
        16 => lines::<16, VERTICAL>(block, matrix, iqt),
        32 => lines::<32, VERTICAL>(block, matrix, iqt),
        64 => lines::<64, VERTICAL>(block, matrix, iqt),
        _ => unreachable!(),
    }
}

/// Accumulate one frequency at a time along contiguous matrix rows.
/// Only one output line is live. Once all its inputs have been read,
/// write it back in place and reuse the same scratch space.
#[inline(never)]
fn lines<const N: usize, const VERTICAL: bool>(block: &mut [i32], matrix: &[i16], iqt: bool) {
    let count = block.len() / N;
    let stride = if VERTICAL { count } else { 1 };
    let rows: &[[i16; N]; N] = matrix
        .as_chunks::<N>()
        .0
        .try_into()
        .expect("square transform");
    for line in 0..count {
        let start = if VERTICAL { line } else { line * N };
        let mut sums = [0i32; N];
        // Check the last sample once so the hot loop can omit per-tap bounds checks.
        assert!(start + (N - 1) * stride < block.len());
        for (freq, basis) in rows.iter().enumerate() {
            let v = block[start + freq * stride];
            if v == 0 {
                continue;
            }
            // The specified dot product narrows to i32 after each pass.
            // Modulo 2^32, narrowing each product and sum is equivalent.
            for (acc, &m) in sums.iter_mut().zip(basis) {
                *acc = acc.wrapping_add(v.wrapping_mul(i32::from(m)));
            }
        }
        if VERTICAL {
            for (i, v) in sums.into_iter().enumerate() {
                block[start + i * stride] = if iqt { renormalize(v) } else { v };
            }
        } else {
            block[start..start + N].copy_from_slice(&sums);
        }
    }
}

/// Look up the transform matrix for `(n_tb_s, tr_type)`. trType 0 reuses
/// the DCT-II matrices; trType 1 (DST-VII) / trType 2 (DCT-VIII) cover
/// the full §8.7.4.3 eqs. 1077-1090 range `nTbS ∈ {4, 8, 16, 32}`.
pub(crate) fn trans_matrix_typed(n_tb_s: usize, tr_type: u32) -> Result<&'static [i16]> {
    match tr_type {
        0 => Ok(trans_matrix(n_tb_s)),
        1 => match n_tb_s {
            4 => Ok(&DST7_4),
            8 => Ok(&DST7_8),
            16 => Ok(&DST7_16),
            32 => Ok(&DST7_32),
            _ => Err(Error::unsupported(format!(
                "evc ATS DST-VII: nTbS ∈ {{4,8,16,32}} implemented; got {n_tb_s}"
            ))),
        },
        2 => match n_tb_s {
            4 => Ok(&DCT8_4),
            8 => Ok(&DCT8_8),
            16 => Ok(&DCT8_16),
            32 => Ok(&DCT8_32),
            _ => Err(Error::unsupported(format!(
                "evc ATS DCT-VIII: nTbS ∈ {{4,8,16,32}} implemented; got {n_tb_s}"
            ))),
        },
        _ => Err(Error::invalid(format!(
            "evc ATS: trType ∈ {{0,1,2}}; got {tr_type}"
        ))),
    }
}

/// Look up the trType=0 (DCT-II) transform matrix for the given size.
/// Returns a row-major `n_tb_s × n_tb_s` slice. `pub(crate)` so the
/// encoder's forward counterpart (`crate::quant_enc`) inverts the same
/// kernels the §8.7.4 inverse applies.
pub(crate) fn trans_matrix(n_tb_s: usize) -> &'static [i16] {
    match n_tb_s {
        2 => &MAT_2,
        4 => &MAT_4,
        8 => &MAT_8,
        16 => &MAT_16,
        32 => mat_32(),
        64 => mat_64(),
        _ => panic!("unsupported transform size {n_tb_s}"),
    }
}

// -------------------------------------------------------------------
// Transform matrices — trType = 0, §8.7.4.3 eq. 1063 onward.
// Row m, column n stored as `m * n_tb_s + n`.
// -------------------------------------------------------------------

#[rustfmt::skip]
static MAT_2: [i16; 4] = [
    64,  64,
    64, -64,
];

#[rustfmt::skip]
static MAT_4: [i16; 16] = [
    64,  64,  64,  64,
    84,  35, -35, -84,
    64, -64, -64,  64,
    35, -84,  84, -35,
];

#[rustfmt::skip]
static MAT_8: [i16; 64] = [
    64,  64,  64,  64,  64,  64,  64,  64,
    89,  75,  50,  18, -18, -50, -75, -89,
    84,  35, -35, -84, -84, -35,  35,  84,
    75, -18, -89, -50,  50,  89,  18, -75,
    64, -64, -64,  64,  64, -64, -64,  64,
    50, -89,  18,  75, -75, -18,  89, -50,
    35, -84,  84, -35, -35,  84, -84,  35,
    18, -50,  75, -89,  89, -75,  50, -18,
];

#[rustfmt::skip]
static MAT_16: [i16; 256] = [
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    90, 87, 80, 70, 57, 43, 26,  9, -9, -26, -43, -57, -70, -80, -87, -90,
    89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89,
    87, 57,  9, -43, -80, -90, -70, -26, 26, 70, 90, 80, 43, -9, -57, -87,
    84, 35, -35, -84, -84, -35, 35, 84, 84, 35, -35, -84, -84, -35, 35, 84,
    80,  9, -70, -87, -26, 57, 90, 43, -43, -90, -57, 26, 87, 70, -9, -80,
    75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75,
    70, -43, -87,  9, 90, 26, -80, -57, 57, 80, -26, -90, -9, 87, 43, -70,
    64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
    57, -80, -26, 90, -9, -87, 43, 70, -70, -43, 87,  9, -90, 26, 80, -57,
    50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50,
    43, -90, 57, 26, -87, 70,  9, -80, 80, -9, -70, 87, -26, -57, 90, -43,
    35, -84, 84, -35, -35, 84, -84, 35, 35, -84, 84, -35, -35, 84, -84, 35,
    26, -70, 90, -80, 43,  9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -26,
    18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18,
     9, -26, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 26, -9,
];

// -------------------------------------------------------------------
// ATS-intra kernels — trType = 1 (DST-VII) and trType = 2 (DCT-VIII),
// §8.7.4.3 eqs. 1077/1078 (DST-VII 4/8) and 1084/1085 (DCT-VIII 4/8).
// Row m, column n stored as `m * n_tb_s + n`.
// -------------------------------------------------------------------

/// DST-VII 4×4 — §8.7.4.3 eq. 1077.
#[rustfmt::skip]
static DST7_4: [i16; 16] = [
    29,  55,  74,  84,
    74,  74,   0, -74,
    84, -29, -74,  55,
    55, -84,  74, -29,
];

/// DST-VII 8×8 — §8.7.4.3 eq. 1078.
#[rustfmt::skip]
static DST7_8: [i16; 64] = [
    16,  32,  46,  59,  70,  79,  84,  87,
    46,  79,  87,  70,  32, -16, -59, -84,
    70,  84,  32, -46, -87, -59,  16,  79,
    84,  46, -59, -79,  16,  87,  32, -70,
    87, -16, -84,  32,  79, -46, -70,  59,
    79, -70, -16,  84, -59, -32,  87, -46,
    59, -87,  70, -16, -46,  84, -79,  32,
    32, -59,  79, -87,  84, -70,  46, -16,
];

/// DCT-VIII 4×4 — §8.7.4.3 eq. 1084.
#[rustfmt::skip]
static DCT8_4: [i16; 16] = [
    84,  74,  55,  29,
    74,   0, -74, -74,
    55, -74, -29,  84,
    29, -74,  84, -55,
];

/// DCT-VIII 8×8 — §8.7.4.3 eq. 1085.
#[rustfmt::skip]
static DCT8_8: [i16; 64] = [
    87,  84,  79,  70,  59,  46,  32,  16,
    84,  59,  16, -32, -70, -87, -79, -46,
    79,  16, -59, -87, -46,  32,  84,  70,
    70, -32, -87, -16,  79,  59, -46, -84,
    59, -70, -46,  79,  32, -84, -16,  87,
    46, -87,  32,  59, -84,  16,  70, -79,
    32, -79,  84, -46, -16,  70, -87,  59,
    16, -46,  70, -84,  87, -79,  59, -32,
];

/// DST-VII 16×16 — §8.7.4.3 eq. 1079.
#[rustfmt::skip]
static DST7_16: [i16; 16*16] = [
      8,  17,  25,  33,  41,  48,  55,  62,  67,  73,  77,  81,  84,  87,  88,  89,
     25,  48,  67,  81,  88,  88,  81,  67,  48,  25,   0, -25, -48, -67, -81, -88,
     41,  73,  88,  84,  62,  25, -17, -55, -81, -89, -77, -48,  -8,  33,  67,  87,
     55,  87,  81,  41, -17, -67, -89, -73, -25,  33,  77,  88,  62,   8, -48, -84,
     67,  88,  48, -25, -81, -81, -25,  48,  88,  67,   0, -67, -88, -48,  25,  81,
     77,  77,   0, -77, -77,   0,  77,  77,   0, -77, -77,   0,  77,  77,   0, -77,
     84,  55, -48, -87,  -8,  81,  62, -41, -88, -17,  77,  67, -33, -89, -25,  73,
     88,  25, -81, -48,  67,  67, -48, -81,  25,  88,   0, -88, -25,  81,  48, -67,
     89,  -8, -88,  17,  87, -25, -84,  33,  81, -41, -77,  48,  73, -55, -67,  62,
     87, -41, -67,  73,  33, -88,   8,  84, -48, -62,  77,  25, -89,  17,  81, -55,
     81, -67, -25,  88, -48, -48,  88, -25, -67,  81,   0, -81,  67,  25, -88,  48,
     73, -84,  25,  55, -89,  48,  33, -87,  67,   8, -77,  81, -17, -62,  88, -41,
     62, -89,  67,  -8, -55,  88, -73,  17,  48, -87,  77, -25, -41,  84, -81,  33,
     48, -81,  88, -67,  25,  25, -67,  88, -81,  48,   0, -48,  81, -88,  67, -25,
     33, -62,  81, -89,  84, -67,  41,  -8, -25,  55, -77,  88, -87,  73, -48,  17,
     17, -33,  48, -62,  73, -81,  87, -89,  88, -84,  77, -67,  55, -41,  25,  -8,
];

/// DCT-VIII 16×16 — §8.7.4.3 eq. 1086.
#[rustfmt::skip]
static DCT8_16: [i16; 16*16] = [
     89,  88,  87,  84,  81,  77,  73,  67,  62,  55,  48,  41,  33,  25,  17,   8,
     88,  81,  67,  48,  25,   0, -25, -48, -67, -81, -88, -88, -81, -67, -48, -25,
     87,  67,  33,  -8, -48, -77, -89, -81, -55, -17,  25,  62,  84,  88,  73,  41,
     84,  48,  -8, -62, -88, -77, -33,  25,  73,  89,  67,  17, -41, -81, -87, -55,
     81,  25, -48, -88, -67,   0,  67,  88,  48, -25, -81, -81, -25,  48,  88,  67,
     77,   0, -77, -77,   0,  77,  77,   0, -77, -77,   0,  77,  77,   0, -77, -77,
     73, -25, -89, -33,  67,  77, -17, -88, -41,  62,  81,  -8, -87, -48,  55,  84,
     67, -48, -81,  25,  88,   0, -88, -25,  81,  48, -67, -67,  48,  81, -25, -88,
     62, -67, -55,  73,  48, -77, -41,  81,  33, -84, -25,  87,  17, -88,  -8,  89,
     55, -81, -17,  89, -25, -77,  62,  48, -84,  -8,  88, -33, -73,  67,  41, -87,
     48, -88,  25,  67, -81,   0,  81, -67, -25,  88, -48, -48,  88, -25, -67,  81,
     41, -88,  62,  17, -81,  77,  -8, -67,  87, -33, -48,  89, -55, -25,  84, -73,
     33, -81,  84, -41, -25,  77, -87,  48,  17, -73,  88, -55,  -8,  67, -89,  62,
     25, -67,  88, -81,  48,   0, -48,  81, -88,  67, -25, -25,  67, -88,  81, -48,
     17, -48,  73, -87,  88, -77,  55, -25,  -8,  41, -67,  84, -89,  81, -62,  33,
      8, -25,  41, -55,  67, -77,  84, -88,  89, -87,  81, -73,  62, -48,  33, -17,
];

/// DST-VII 32×32 — §8.7.4.3 eqs. 1080-1083 (transMatrixCol0to15 |
/// transMatrixCol16to31, assembled into the full row-major 32×32).
#[rustfmt::skip]
static DST7_32: [i16; 32*32] = [
      4,   9,  13,  17,  21,  26,  30,  34,  38,  42,  46,  49,  53,  56,  60,  63,  66,  69,  71,  74,  76,  78,  81,  82,  84,  85,  87,  88,  89,  89,  90,  90,
     13,  26,  38,  49,  60,  69,  76,  82,  87,  89,  90,  89,  85,  81,  74,  66,  56,  46,  34,  21,   9,  -4, -17, -30, -42, -53, -63, -71, -78, -84, -88, -90,
     21,  42,  60,  74,  84,  89,  89,  84,  74,  60,  42,  21,   0, -21, -42, -60, -74, -84, -89, -89, -84, -74, -60, -42, -21,   0,  21,  42,  60,  74,  84,  89,
     30,  56,  76,  88,  89,  81,  63,  38,   9, -21, -49, -71, -85, -90, -84, -69, -46, -17,  13,  42,  66,  82,  90,  87,  74,  53,  26,  -4, -34, -60, -78, -89,
     38,  69,  87,  89,  74,  46,   9, -30, -63, -84, -90, -78, -53, -17,  21,  56,  81,  90,  82,  60,  26, -13, -49, -76, -89, -85, -66, -34,   4,  42,  71,  88,
     46,  78,  90,  76,  42,  -4, -49, -81, -90, -74, -38,   9,  53,  82,  89,  71,  34, -13, -56, -84, -89, -69, -30,  17,  60,  85,  88,  66,  26, -21, -63, -87,
     53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,
     60,  89,  74,  21, -42, -84, -84, -42,  21,  74,  89,  60,   0, -60, -89, -74, -21,  42,  84,  84,  42, -21, -74, -89, -60,   0,  60,  89,  74,  21, -42, -84,
     66,  90,  56, -13, -74, -88, -46,  26,  81,  84,  34, -38, -85, -78, -21,  49,  89,  71,   9, -60, -90, -63,   4,  69,  89,  53, -17, -76, -87, -42,  30,  82,
     71,  87,  34, -46, -89, -63,  13,  78,  82,  21, -56, -90, -53,  26,  84,  76,   9, -66, -89, -42,  38,  88,  69,  -4, -74, -85, -30,  49,  90,  60, -17, -81,
     76,  81,   9, -71, -84, -17,  66,  87,  26, -60, -89, -34,  53,  90,  42, -46, -90, -49,  38,  89,  56, -30, -88, -63,  21,  85,  69, -13, -82, -74,   4,  78,
     81,  71, -17, -87, -60,  34,  90,  46, -49, -89, -30,  63,  85,  13, -74, -78,   4,  82,  69, -21, -88, -56,  38,  90,  42, -53, -89, -26,  66,  84,   9, -76,
     84,  60, -42, -89, -21,  74,  74, -21, -89, -42,  60,  84,   0, -84, -60,  42,  89,  21, -74, -74,  21,  89,  42, -60, -84,   0,  84,  60, -42, -89, -21,  74,
     87,  46, -63, -78,  21,  90,  26, -76, -66,  42,  88,   4, -85, -49,  60,  81, -17, -90, -30,  74,  69, -38, -89,  -9,  84,  53, -56, -82,  13,  89,  34, -71,
     89,  30, -78, -56,  60,  76, -34, -88,   4,  89,  26, -81, -53,  63,  74, -38, -87,   9,  90,  21, -82, -49,  66,  71, -42, -85,  13,  90,  17, -84, -46,  69,
     90,  13, -88, -26,  84,  38, -78, -49,  71,  60, -63, -69,  53,  76, -42, -82,  30,  87, -17, -89,   4,  90,   9, -89, -21,  85,  34, -81, -46,  74,  56, -66,
     90,  -4, -90,   9,  89, -13, -89,  17,  88, -21, -87,  26,  85, -30, -84,  34,  82, -38, -81,  42,  78, -46, -76,  49,  74, -53, -71,  56,  69, -60, -66,  63,
     89, -21, -84,  42,  74, -60, -60,  74,  42, -84, -21,  89,   0, -89,  21,  84, -42, -74,  60,  60, -74, -42,  84,  21, -89,   0,  89, -21, -84,  42,  74, -60,
     88, -38, -71,  69,  42, -87,  -4,  89, -34, -74,  66,  46, -85,  -9,  89, -30, -76,  63,  49, -84, -13,  90, -26, -78,  60,  53, -82, -17,  90, -21, -81,  56,
     85, -53, -53,  85,   0, -85,  53,  53, -85,   0,  85, -53, -53,  85,   0, -85,  53,  53, -85,   0,  85, -53, -53,  85,   0, -85,  53,  53, -85,   0,  85, -53,
     82, -66, -30,  90, -42, -56,  87, -13, -76,  74,  17, -88,  53,  46, -89,  26,  69, -81,  -4,  84, -63, -34,  90, -38, -60,  85,  -9, -78,  71,  21, -89,  49,
     78, -76,  -4,  81, -74,  -9,  82, -71, -13,  84, -69, -17,  85, -66, -21,  87, -63, -26,  88, -60, -30,  89, -56, -34,  89, -53, -38,  90, -49, -42,  90, -46,
     74, -84,  21,  60, -89,  42,  42, -89,  60,  21, -84,  74,   0, -74,  84, -21, -60,  89, -42, -42,  89, -60, -21,  84, -74,   0,  74, -84,  21,  60, -89,  42,
     69, -89,  46,  30, -84,  78, -17, -56,  90, -60, -13,  76, -85,  34,  42, -88,  71,  -4, -66,  89, -49, -26,  82, -81,  21,  53, -90,  63,   9, -74,  87, -38,
     63, -90,  66,  -4, -60,  90, -69,   9,  56, -89,  71, -13, -53,  89, -74,  17,  49, -88,  76, -21, -46,  87, -78,  26,  42, -85,  81, -30, -38,  84, -82,  34,
     56, -88,  81, -38, -21,  71, -90,  69, -17, -42,  82, -87,  53,   4, -60,  89, -78,  34,  26, -74,  90, -66,  13,  46, -84,  85, -49,  -9,  63, -89,  76, -30,
     49, -82,  89, -66,  21,  30, -71,  90, -78,  42,   9, -56,  85, -87,  60, -13, -38,  76, -90,  74, -34, -17,  63, -88,  84, -53,   4,  46, -81,  89, -69,  26,
     42, -74,  89, -84,  60, -21, -21,  60, -84,  89, -74,  42,   0, -42,  74, -89,  84, -60,  21,  21, -60,  84, -89,  74, -42,   0,  42, -74,  89, -84,  60, -21,
     34, -63,  82, -90,  84, -66,  38,  -4, -30,  60, -81,  90, -85,  69, -42,   9,  26, -56,  78, -89,  87, -71,  46, -13, -21,  53, -76,  89, -88,  74, -49,  17,
     26, -49,  69, -82,  89, -89,  81, -66,  46, -21,  -4,  30, -53,  71, -84,  90, -88,  78, -63,  42, -17,  -9,  34, -56,  74, -85,  90, -87,  76, -60,  38, -13,
     17, -34,  49, -63,  74, -82,  88, -90,  89, -84,  76, -66,  53, -38,  21,  -4, -13,  30, -46,  60, -71,  81, -87,  90, -89,  85, -78,  69, -56,  42, -26,   9,
      9, -17,  26, -34,  42, -49,  56, -63,  69, -74,  78, -82,  85, -88,  89, -90,  90, -89,  87, -84,  81, -76,  71, -66,  60, -53,  46, -38,  30, -21,  13,  -4,
];

/// DCT-VIII 32×32 — §8.7.4.3 eqs. 1087-1090 (transMatrixCol0to15 |
/// transMatrixCol16to31, assembled into the full row-major 32×32).
#[rustfmt::skip]
static DCT8_32: [i16; 32*32] = [
     90,  90,  89,  89,  88,  87,  85,  84,  82,  81,  78,  76,  74,  71,  69,  66,  63,  60,  56,  53,  49,  46,  42,  38,  34,  30,  26,  21,  17,  13,   9,   4,
     90,  88,  84,  78,  71,  63,  53,  42,  30,  17,   4,  -9, -21, -34, -46, -56, -66, -74, -81, -85, -89, -90, -89, -87, -82, -76, -69, -60, -49, -38, -26, -13,
     89,  84,  74,  60,  42,  21,   0, -21, -42, -60, -74, -84, -89, -89, -84, -74, -60, -42, -21,   0,  21,  42,  60,  74,  84,  89,  89,  84,  74,  60,  42,  21,
     89,  78,  60,  34,   4, -26, -53, -74, -87, -90, -82, -66, -42, -13,  17,  46,  69,  84,  90,  85,  71,  49,  21,  -9, -38, -63, -81, -89, -88, -76, -56, -30,
     88,  71,  42,   4, -34, -66, -85, -89, -76, -49, -13,  26,  60,  82,  90,  81,  56,  21, -17, -53, -78, -90, -84, -63, -30,   9,  46,  74,  89,  87,  69,  38,
     87,  63,  21, -26, -66, -88, -85, -60, -17,  30,  69,  89,  84,  56,  13, -34, -71, -89, -82, -53,  -9,  38,  74,  90,  81,  49,   4, -42, -76, -90, -78, -46,
     85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,   0, -53, -85, -85, -53,   0,  53,  85,  85,  53,
     84,  42, -21, -74, -89, -60,   0,  60,  89,  74,  21, -42, -84, -84, -42,  21,  74,  89,  60,   0, -60, -89, -74, -21,  42,  84,  84,  42, -21, -74, -89, -60,
     82,  30, -42, -87, -76, -17,  53,  89,  69,   4, -63, -90, -60,   9,  71,  89,  49, -21, -78, -85, -38,  34,  84,  81,  26, -46, -88, -74, -13,  56,  90,  66,
     81,  17, -60, -90, -49,  30,  85,  74,   4, -69, -88, -38,  42,  89,  66,  -9, -76, -84, -26,  53,  90,  56, -21, -82, -78, -13,  63,  89,  46, -34, -87, -71,
     78,   4, -74, -82, -13,  69,  85,  21, -63, -88, -30,  56,  89,  38, -49, -90, -46,  42,  90,  53, -34, -89, -60,  26,  87,  66, -17, -84, -71,   9,  81,  76,
     76,  -9, -84, -66,  26,  89,  53, -42, -90, -38,  56,  88,  21, -69, -82,  -4,  78,  74, -13, -85, -63,  30,  89,  49, -46, -90, -34,  60,  87,  17, -71, -81,
     74, -21, -89, -42,  60,  84,   0, -84, -60,  42,  89,  21, -74, -74,  21,  89,  42, -60, -84,   0,  84,  60, -42, -89, -21,  74,  74, -21, -89, -42,  60,  84,
     71, -34, -89, -13,  82,  56, -53, -84,   9,  89,  38, -69, -74,  30,  90,  17, -81, -60,  49,  85,  -4, -88, -42,  66,  76, -26, -90, -21,  78,  63, -46, -87,
     69, -46, -84,  17,  90,  13, -85, -42,  71,  66, -49, -82,  21,  90,   9, -87, -38,  74,  63, -53, -81,  26,  89,   4, -88, -34,  76,  60, -56, -78,  30,  89,
     66, -56, -74,  46,  81, -34, -85,  21,  89,  -9, -90,  -4,  89,  17, -87, -30,  82,  42, -76, -53,  69,  63, -60, -71,  49,  78, -38, -84,  26,  88, -13, -90,
     63, -66, -60,  69,  56, -71, -53,  74,  49, -76, -46,  78,  42, -81, -38,  82,  34, -84, -30,  85,  26, -87, -21,  88,  17, -89, -13,  89,   9, -90,  -4,  90,
     60, -74, -42,  84,  21, -89,   0,  89, -21, -84,  42,  74, -60, -60,  74,  42, -84, -21,  89,   0, -89,  21,  84, -42, -74,  60,  60, -74, -42,  84,  21, -89,
     56, -81, -21,  90, -17, -82,  53,  60, -78, -26,  90, -13, -84,  49,  63, -76, -30,  89,  -9, -85,  46,  66, -74, -34,  89,  -4, -87,  42,  69, -71, -38,  88,
     53, -85,   0,  85, -53, -53,  85,   0, -85,  53,  53, -85,   0,  85, -53, -53,  85,   0, -85,  53,  53, -85,   0,  85, -53, -53,  85,   0, -85,  53,  53, -85,
     49, -89,  21,  71, -78,  -9,  85, -60, -38,  90, -34, -63,  84,  -4, -81,  69,  26, -89,  46,  53, -88,  17,  74, -76, -13,  87, -56, -42,  90, -30, -66,  82,
     46, -90,  42,  49, -90,  38,  53, -89,  34,  56, -89,  30,  60, -88,  26,  63, -87,  21,  66, -85,  17,  69, -84,  13,  71, -82,   9,  74, -81,   4,  76, -78,
     42, -89,  60,  21, -84,  74,   0, -74,  84, -21, -60,  89, -42, -42,  89, -60, -21,  84, -74,   0,  74, -84,  21,  60, -89,  42,  42, -89,  60,  21, -84,  74,
     38, -87,  74,  -9, -63,  90, -53, -21,  81, -82,  26,  49, -89,  66,   4, -71,  88, -42, -34,  85, -76,  13,  60, -90,  56,  17, -78,  84, -30, -46,  89, -69,
     34, -82,  84, -38, -30,  81, -85,  42,  26, -78,  87, -46, -21,  76, -88,  49,  17, -74,  89, -53, -13,  71, -89,  56,   9, -69,  90, -60,  -4,  66, -90,  63,
     30, -76,  89, -63,   9,  49, -85,  84, -46, -13,  66, -90,  74, -26, -34,  78, -89,  60,  -4, -53,  87, -82,  42,  17, -69,  90, -71,  21,  38, -81,  88, -56,
     26, -69,  89, -81,  46,   4, -53,  84, -88,  63, -17, -34,  74, -90,  76, -38, -13,  60, -87,  85, -56,   9,  42, -78,  90, -71,  30,  21, -66,  89, -82,  49,
     21, -60,  84, -89,  74, -42,   0,  42, -74,  89, -84,  60, -21, -21,  60, -84,  89, -74,  42,   0, -42,  74, -89,  84, -60,  21,  21, -60,  84, -89,  74, -42,
     17, -49,  74, -88,  89, -76,  53, -21, -13,  46, -71,  87, -89,  78, -56,  26,   9, -42,  69, -85,  90, -81,  60, -30,  -4,  38, -66,  84, -90,  82, -63,  34,
     13, -38,  60, -76,  87, -90,  85, -74,  56, -34,   9,  17, -42,  63, -78,  88, -90,  84, -71,  53, -30,   4,  21, -46,  66, -81,  89, -89,  82, -69,  49, -26,
      9, -26,  42, -56,  69, -78,  85, -89,  90, -87,  81, -71,  60, -46,  30, -13,  -4,  21, -38,  53, -66,  76, -84,  89, -90,  88, -82,  74, -63,  49, -34,  17,
      4, -13,  21, -30,  38, -46,  53, -60,  66, -71,  76, -81,  84, -87,  89, -90,  90, -89,  88, -85,  82, -78,  74, -69,  63, -56,  49, -42,  34, -26,  17,  -9,
];

// 32x32 matrix from §8.7.4.3 eq. 1067 onward — rebuilt from the spec's
// two halves COL0TO15 (32 rows × 16 cols filling cols 0..15 of all rows)
// and COL16TO31 (32 rows × 16 cols filling cols 16..31 of all rows). The
// spec's textual indexing in eq. 1067/1069 has the m/n ranges
// transposed; the natural reading (and the only one consistent with the
// 32×16 source-table dimensions) is used here.
static MAT_32_BUF: std::sync::OnceLock<Vec<i16>> = std::sync::OnceLock::new();

fn mat_32() -> &'static [i16] {
    MAT_32_BUF
        .get_or_init(|| {
            #[rustfmt::skip]
            const COL0TO15: [i16; 32 * 16] = [
                64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
                90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 47, 39, 30, 22, 13,  4,
                90, 87, 80, 70, 57, 43, 26,  9, -9, -26, -43, -57, -70, -80, -87, -90,
                90, 82, 67, 47, 22, -4, -30, -54, -73, -85, -90, -88, -78, -61, -39, -13,
                89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89,
                88, 67, 30, -13, -54, -82, -90, -78, -47, -4, 39, 73, 90, 85, 61, 22,
                87, 57,  9, -43, -80, -90, -70, -26, 26, 70, 90, 80, 43, -9, -57, -87,
                85, 47, -13, -67, -90, -73, -22, 39, 82, 88, 54, -4, -61, -90, -78, -30,
                84, 35, -35, -84, -84, -35, 35, 84, 84, 35, -35, -84, -84, -35, 35, 84,
                82, 22, -54, -90, -61, 13, 78, 85, 30, -47, -90, -67,  4, 73, 88, 39,
                80,  9, -70, -87, -26, 57, 90, 43, -43, -90, -57, 26, 87, 70, -9, -80,
                78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 30, 90, 54, -39, -90, -47,
                75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75,
                73, -30, -90, -22, 78, 67, -39, -90, -13, 82, 61, -47, -88, -4, 85, 54,
                70, -43, -87,  9, 90, 26, -80, -57, 57, 80, -26, -90, -9, 87, 43, -70,
                67, -54, -78, 39, 85, -22, -90,  4, 90, 13, -88, -30, 82, 47, -73, -61,
                64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
                61, -73, -47, 82, 30, -88, -13, 90, -4, -90, 22, 85, -39, -78, 54, 67,
                57, -80, -26, 90, -9, -87, 43, 70, -70, -43, 87,  9, -90, 26, 80, -57,
                54, -85, -4, 88, -47, -61, 82, 13, -90, 39, 67, -78, -22, 90, -30, -73,
                50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50,
                47, -90, 39, 54, -90, 30, 61, -88, 22, 67, -85, 13, 73, -82,  4, 78,
                43, -90, 57, 26, -87, 70,  9, -80, 80, -9, -70, 87, -26, -57, 90, -43,
                39, -88, 73, -4, -67, 90, -47, -30, 85, -78, 13, 61, -90, 54, 22, -82,
                35, -84, 84, -35, -35, 84, -84, 35, 35, -84, 84, -35, -35, 84, -84, 35,
                30, -78, 90, -61,  4, 54, -88, 82, -39, -22, 73, -90, 67, -13, -47, 85,
                26, -70, 90, -80, 43,  9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -26,
                22, -61, 85, -90, 73, -39, -4, 47, -78, 90, -82, 54, -13, -30, 67, -88,
                18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18,
                13, -39, 61, -78, 88, -90, 85, -73, 54, -30,  4, 22, -47, 67, -82, 90,
                 9, -26, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 26, -9,
                 4, -13, 22, -30, 39, -47, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90,
            ];
            #[rustfmt::skip]
            const COL16TO31: [i16; 32 * 16] = [
                64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
                -4, -13, -22, -30, -39, -47, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90,
                -90, -87, -80, -70, -57, -43, -26, -9,  9, 26, 43, 57, 70, 80, 87, 90,
                13, 39, 61, 78, 88, 90, 85, 73, 54, 30,  4, -22, -47, -67, -82, -90,
                89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89,
                -22, -61, -85, -90, -73, -39,  4, 47, 78, 90, 82, 54, 13, -30, -67, -88,
                -87, -57, -9, 43, 80, 90, 70, 26, -26, -70, -90, -80, -43,  9, 57, 87,
                30, 78, 90, 61,  4, -54, -88, -82, -39, 22, 73, 90, 67, 13, -47, -85,
                84, 35, -35, -84, -84, -35, 35, 84, 84, 35, -35, -84, -84, -35, 35, 84,
                -39, -88, -73, -4, 67, 90, 47, -30, -85, -78, -13, 61, 90, 54, -22, -82,
                -80, -9, 70, 87, 26, -57, -90, -43, 43, 90, 57, -26, -87, -70,  9, 80,
                47, 90, 39, -54, -90, -30, 61, 88, 22, -67, -85, -13, 73, 82,  4, -78,
                75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75,
                -54, -85,  4, 88, 47, -61, -82, 13, 90, 39, -67, -78, 22, 90, 30, -73,
                -70, 43, 87, -9, -90, -26, 80, 57, -57, -80, 26, 90,  9, -87, -43, 70,
                61, 73, -47, -82, 30, 88, -13, -90, -4, 90, 22, -85, -39, 78, 54, -67,
                64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
                -67, -54, 78, 39, -85, -22, 90,  4, -90, 13, 88, -30, -82, 47, 73, -61,
                -57, 80, 26, -90,  9, 87, -43, -70, 70, 43, -87, -9, 90, -26, -80, 57,
                73, 30, -90, 22, 78, -67, -39, 90, -13, -82, 61, 47, -88,  4, 85, -54,
                50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50,
                -78, -4, 82, -73, -13, 85, -67, -22, 88, -61, -30, 90, -54, -39, 90, -47,
                -43, 90, -57, -26, 87, -70, -9, 80, -80,  9, 70, -87, 26, 57, -90, 43,
                82, -22, -54, 90, -61, -13, 78, -85, 30, 47, -90, 67,  4, -73, 88, -39,
                35, -84, 84, -35, -35, 84, -84, 35, 35, -84, 84, -35, -35, 84, -84, 35,
                -85, 47, 13, -67, 90, -73, 22, 39, -82, 88, -54, -4, 61, -90, 78, -30,
                -26, 70, -90, 80, -43, -9, 57, -87, 87, -57,  9, 43, -80, 90, -70, 26,
                88, -67, 30, 13, -54, 82, -90, 78, -47,  4, 39, -73, 90, -85, 61, -22,
                18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18,
                -90, 82, -67, 47, -22, -4, 30, -54, 73, -85, 90, -88, 78, -61, 39, -13,
                -9, 26, -43, 57, -70, 80, -87, 90, -90, 87, -80, 70, -57, 43, -26,  9,
                90, -90, 88, -85, 82, -78, 73, -67, 61, -54, 47, -39, 30, -22, 13, -4,
            ];
            let mut m = vec![0i16; 32 * 32];
            for r in 0..32 {
                for c in 0..16 {
                    m[r * 32 + c] = COL0TO15[r * 16 + c];
                    m[r * 32 + 16 + c] = COL16TO31[r * 16 + c];
                }
            }
            m
        })
        .as_slice()
}

/// 64×64 matrix from §8.7.4.3 eq. 1071-1076. The spec's `transMatrixCol0to15`
/// and `transMatrixCol16to31` cover cols 0..31 of all 64 rows; we verified
/// every printed entry against the closed-form
/// `M[m][n] = round(64·√2·cos(π·m·(2n+1)/128))` for m≥1 (M[0][n] = 64).
/// Cols 32..63 are filled from the same formula, dodging the m/n typos
/// in eq. 1075 / 1076.
static MAT_64_BUF: std::sync::OnceLock<Vec<i16>> = std::sync::OnceLock::new();

fn mat_64() -> &'static [i16] {
    MAT_64_BUF
        .get_or_init(|| {
            // Build all 64×64 entries via the EVC integer-DCT-II formula.
            //   M[0][n] = 64
            //   M[m][n] = round(64 · sqrt(2) · cos(pi · m · (2n+1) / 128))  for m >= 1
            // f64 trig with `as i16` rounding is exact for every entry we
            // could cross-check against the spec's printed COL0TO15 /
            // COL16TO31 (cols 0..31, rows 0..63).
            let mut m = vec![0i16; 64 * 64];
            for slot in m.iter_mut().take(64) {
                *slot = 64; // row 0 = DC
            }
            let scale = 64.0_f64 * std::f64::consts::SQRT_2;
            for row in 1..64 {
                for col in 0..64 {
                    let theta =
                        std::f64::consts::PI * (row as f64) * (2.0 * (col as f64) + 1.0) / 128.0;
                    let v = (scale * theta.cos()).round() as i32;
                    debug_assert!(
                        (-90..=90).contains(&v),
                        "row {row} col {col} out of [-90,90]: {v}"
                    );
                    m[row * 64 + col] = v as i16;
                }
            }
            m
        })
        .as_slice()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Literal §8.7.4.2 dot products with wide intermediates, including
    // rectangular blocks and every valid pair of ATS kernels.
    fn reference(src: &[i32], w: usize, h: usize, hor: u32, ver: u32, iqt: bool) -> Vec<i32> {
        let mv = trans_matrix_typed(h, ver).unwrap();
        let mh = trans_matrix_typed(w, hor).unwrap();
        let mut mid = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                let value = (0..h)
                    .map(|k| i64::from(src[k * w + x]) * i64::from(mv[k * h + y]))
                    .sum::<i64>() as i32;
                mid[y * w + x] = if iqt {
                    ((i64::from(value) + 64) >> 7).clamp(-32768, 32767) as i32
                } else {
                    value
                };
            }
        }
        let mut out = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = (0..w)
                    .map(|k| i64::from(mid[y * w + k]) * i64::from(mh[k * w + x]))
                    .sum::<i64>() as i32;
            }
        }
        out
    }

    #[test]
    fn all_shapes_and_kernels_match_wide_dot_products() {
        let axes = [2, 4, 8, 16, 32, 64]
            .into_iter()
            .flat_map(|n| {
                (0..=if (4..=32).contains(&n) { 2 } else { 0 }).map(move |kind| (n, kind))
            })
            .collect::<Vec<_>>();
        for &(w, hor) in &axes {
            for &(h, ver) in &axes {
                for iqt in [false, true] {
                    for mode in 0..4 {
                        let mut src: Vec<_> = (0..w * h)
                            .map(|i| match mode {
                                0 if i == 0 => -32767,
                                1 if i % 11 == 1 => 32767,
                                2 => ((i as i32 * 719 + 119) & 65535) - 32768,
                                3 => (i as i32)
                                    .wrapping_mul(1_234_567_891)
                                    .wrapping_add(i32::MAX),
                                _ => 0,
                            })
                            .collect();
                        let want = reference(&src, w, h, hor, ver, iqt);
                        inverse_transform_ats(&mut src, w, h, hor, ver, iqt).unwrap();
                        assert_eq!(src, want, "{w}x{h} H{hor} V{ver} {iqt} mode {mode}");
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_transform_dc_only_4x4() {
        let mut coeffs = [0; 16];
        coeffs[0] = 1;
        inverse_transform(&mut coeffs, 4, 4, false).unwrap();
        assert_eq!(coeffs, [64 * 64; 16]);
    }

    #[test]
    fn inverse_transform_first_horizontal_frequency() {
        let mut coeffs = [0; 16];
        coeffs[1] = 1;
        inverse_transform(&mut coeffs, 4, 4, false).unwrap();
        for &row in coeffs.as_chunks::<4>().0 {
            assert_eq!(row, [84 * 64, 35 * 64, -35 * 64, -84 * 64]);
        }
    }

    /// ATS trType 0/0 must reproduce the plain DCT-II inverse exactly
    /// (the trType-0 lookup reuses the same matrices).
    #[test]
    fn ats_trtype0_matches_plain() {
        let mut a = vec![0i32; 16];
        a[0] = 1;
        a[5] = 3;
        let mut b = a.clone();
        inverse_transform(&mut a, 4, 4, false).unwrap();
        inverse_transform_ats(&mut b, 4, 4, 0, 0, false).unwrap();
        assert_eq!(a, b);
    }

    /// The DC impulse selects row zero of the DST-VII kernel in both passes.
    #[test]
    fn ats_dst7_4x4_dc() {
        let mut coeffs = vec![0i32; 4 * 4];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 4, 4, 1, 1, false).unwrap();
        assert_eq!(coeffs[0], 29 * 29);
        assert_eq!(coeffs[1], 55 * 29);
        assert_eq!(coeffs[4], 29 * 55);
        assert_eq!(coeffs[5], 55 * 55);
    }

    /// DCT-VIII 4×4 single-DC. Both stages DCT-VIII (trType 2), column 0 =
    /// [84,74,55,29]. coeffs[0] = 84*84, coeffs[1] = 74*84, coeffs[4] =
    /// 84*74, coeffs[5] = 74*74.
    #[test]
    fn ats_dct8_4x4_dc() {
        let mut coeffs = vec![0i32; 16];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 4, 4, 2, 2, false).unwrap();
        assert_eq!(coeffs[0], 84 * 84);
        assert_eq!(coeffs[1], 74 * 84);
        assert_eq!(coeffs[4], 84 * 74);
        assert_eq!(coeffs[5], 74 * 74);
    }

    /// A horizontal DST-VII and vertical DCT-VIII must select different bases.
    #[test]
    fn ats_mixed_kernels_dc() {
        let mut coeffs = vec![0i32; 16];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 4, 4, 1, 2, false).unwrap();
        assert_eq!(coeffs[0], 84 * 29);
        assert_eq!(coeffs[1], 84 * 55);
        assert_eq!(coeffs[4], 74 * 29);
    }

    /// 8×8 DST-VII / DCT-VIII zero input → zero output (matrix integrity).
    #[test]
    fn ats_8x8_zero() {
        for (h, v) in [(1u32, 1u32), (2, 2), (1, 2), (2, 1)] {
            let mut coeffs = vec![0i32; 64];
            inverse_transform_ats(&mut coeffs, 8, 8, h, v, false).unwrap();
            assert!(coeffs.iter().all(|&c| c == 0));
        }
    }

    /// DST-VII / DCT-VIII outside the §8.7.4.3 `{4,8,16,32}` range surface
    /// Unsupported (64 is not an ATS transform size); never a panic.
    #[test]
    fn ats_unsupported_size_errors() {
        let mut coeffs = vec![0i32; 64 * 64];
        assert!(inverse_transform_ats(&mut coeffs, 64, 64, 1, 1, false).is_err());
        assert!(inverse_transform_ats(&mut coeffs, 64, 64, 2, 0, false).is_err());
        // trType 2 with nTbS = 2 is also out of range.
        let mut small = vec![0i32; 4];
        assert!(inverse_transform_ats(&mut small, 2, 2, 1, 1, false).is_err());
    }

    /// 32×32 DST-VII / DCT-VIII zero input → zero output (matrix integrity).
    #[test]
    fn ats_32x32_zero() {
        for (h, v) in [(1u32, 1u32), (2, 2), (1, 2), (2, 1)] {
            let mut coeffs = vec![0i32; 32 * 32];
            inverse_transform_ats(&mut coeffs, 32, 32, h, v, false).unwrap();
            assert!(coeffs.iter().all(|&c| c == 0));
        }
    }

    /// The DC impulse selects row zero of the DST-VII kernel in both passes.
    #[test]
    fn ats_dst7_32x32_dc() {
        let mut coeffs = vec![0i32; 32 * 32];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 32, 32, 1, 1, false).unwrap();
        assert_eq!(coeffs[0], 4 * 4);
        assert_eq!(coeffs[1], 9 * 4);
        assert_eq!(coeffs[32], 4 * 9);
        assert_eq!(coeffs[33], 9 * 9);
    }

    /// DCT-VIII 32×32 single-DC. Column 0 of [`DCT8_32`] starts
    /// [90,90,89,89,...]; e_row0 = 90. coeffs[0] = 90*90, coeffs[1] =
    /// 90*90, coeffs[32] = 90*90, coeffs[64] (row 2 col 0) = 90*89.
    #[test]
    fn ats_dct8_32x32_dc() {
        let mut coeffs = vec![0i32; 32 * 32];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 32, 32, 2, 2, false).unwrap();
        assert_eq!(coeffs[0], 90 * 90);
        assert_eq!(coeffs[1], 90 * 90);
        assert_eq!(coeffs[32], 90 * 90);
        assert_eq!(coeffs[64], 90 * 89);
    }

    /// 16×16 DST-VII / DCT-VIII zero input → zero output (matrix integrity).
    #[test]
    fn ats_16x16_zero() {
        for (h, v) in [(1u32, 1u32), (2, 2), (1, 2), (2, 1)] {
            let mut coeffs = vec![0i32; 16 * 16];
            inverse_transform_ats(&mut coeffs, 16, 16, h, v, false).unwrap();
            assert!(coeffs.iter().all(|&c| c == 0));
        }
    }

    /// The DC impulse selects row zero of the DST-VII kernel in both passes.
    #[test]
    fn ats_dst7_16x16_dc() {
        let mut coeffs = vec![0i32; 16 * 16];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 16, 16, 1, 1, false).unwrap();
        assert_eq!(coeffs[0], 8 * 8);
        assert_eq!(coeffs[1], 17 * 8);
        assert_eq!(coeffs[16], 8 * 17);
        assert_eq!(coeffs[17], 17 * 17);
    }

    /// DCT-VIII 16×16 single-DC. Column 0 of [`DCT8_16`] =
    /// [89,88,87,84,81,77,73,67,62,55,48,41,33,25,17,8]; e_row0 = 89.
    /// coeffs[0] = 89*89, coeffs[1] = 88*89, coeffs[16] = 89*88.
    #[test]
    fn ats_dct8_16x16_dc() {
        let mut coeffs = vec![0i32; 16 * 16];
        coeffs[0] = 1;
        inverse_transform_ats(&mut coeffs, 16, 16, 2, 2, false).unwrap();
        assert_eq!(coeffs[0], 89 * 89);
        assert_eq!(coeffs[1], 88 * 89);
        assert_eq!(coeffs[16], 89 * 88);
    }

    /// The EVC DCT-VIII tables are the row-signed column-reversal of the
    /// DST-VII tables of the same size:
    /// `DCT8[m][n] == (m&1 ? -1 : 1) * DST7[m][N-1-n]`. This relation,
    /// derived purely from the spec's literal §8.7.4.3 tables, holds for
    /// 4/8/16/32 and cross-validates both transcriptions against each other.
    #[test]
    fn dct8_is_signed_reflection_of_dst7() {
        let cases: [(&[i16], &[i16], usize); 4] = [
            (&DST7_4, &DCT8_4, 4),
            (&DST7_8, &DCT8_8, 8),
            (&DST7_16, &DCT8_16, 16),
            (&DST7_32, &DCT8_32, 32),
        ];
        for (dst7, dct8, n) in cases {
            for m in 0..n {
                for k in 0..n {
                    let sign = if m & 1 == 1 { -1 } else { 1 };
                    assert_eq!(
                        dct8[m * n + k],
                        sign * dst7[m * n + (n - 1 - k)],
                        "size {n}, row {m}, col {k}"
                    );
                }
            }
        }
    }

    /// 8x8 zero coefficients yield zero residuals.
    #[test]
    fn inverse_transform_zero_8x8() {
        let mut coeffs = vec![0i32; 64];
        inverse_transform(&mut coeffs, 8, 8, false).unwrap();
        assert!(coeffs.iter().all(|&v| v == 0));
    }

    /// 2x2 inverse DCT — just verify the matrix multiply is right.
    /// coeffs = [1, 0; 0, 0] →
    ///   col 0 = [1, 0]; row 0 of mat_2 = [64, 64]
    ///   so vert pass column 0 = [64, 64]; column 1 = 0.
    /// After vert pass: row 0 = [64, 0]; row 1 = [64, 0].
    /// horiz pass per row: row 0 → [64*64, 64*64] = [4096, 4096].
    #[test]
    fn inverse_transform_2x2() {
        let mut coeffs = vec![1, 0, 0, 0];
        inverse_transform(&mut coeffs, 2, 2, false).unwrap();
        for v in &coeffs {
            assert_eq!(*v, 4096);
        }
    }

    /// 32x32 size: ensure mat_32() construction yields the right shape
    /// and the DC row is all 64s.
    #[test]
    fn mat_32_initialises() {
        let m = mat_32();
        assert_eq!(m.len(), 32 * 32);
        for (c, v) in m.iter().enumerate().take(32) {
            assert_eq!(*v, 64, "row 0 col {c} must be 64");
        }
    }

    /// A 16x16 zero coefficient block also produces zero output.
    #[test]
    fn inverse_transform_zero_16x16() {
        let mut coeffs = vec![0i32; 256];
        inverse_transform(&mut coeffs, 16, 16, false).unwrap();
        assert!(coeffs.iter().all(|&v| v == 0));
    }

    /// Round-5: 64×64 transform supported.
    #[test]
    fn inverse_transform_zero_64x64() {
        let mut coeffs = vec![0i32; 64 * 64];
        inverse_transform(&mut coeffs, 64, 64, false).unwrap();
        assert!(coeffs.iter().all(|&v| v == 0));
    }

    #[test]
    fn inverse_transform_dc_only_64x64() {
        let mut coeffs = vec![0; 64 * 64];
        coeffs[0] = 1;
        inverse_transform(&mut coeffs, 64, 64, false).unwrap();
        assert_eq!(coeffs, vec![64 * 64; 64 * 64]);
    }

    #[test]
    fn rejects_unsupported_size() {
        let mut coeffs = vec![0i32; 9];
        let err = inverse_transform(&mut coeffs, 3, 3, false).unwrap_err();
        assert!(format!("{err}").contains("nTbS"));
    }

    /// 64×64 matrix DC row is all 64s (trivial spec sanity).
    #[test]
    fn mat_64_dc_row_is_64s() {
        let m = mat_64();
        assert_eq!(m.len(), 64 * 64);
        for (c, &v) in m.iter().take(64).enumerate() {
            assert_eq!(v, 64, "row 0 col {c} must be 64");
        }
        // Spec eq. 1072 row 1 col 0..15 should match.
        let row1_col0_15 = [
            90, 90, 90, 89, 88, 87, 86, 84, 83, 81, 79, 76, 74, 71, 69, 66,
        ];
        for (c, &expect) in row1_col0_15.iter().enumerate() {
            assert_eq!(m[64 + c], expect, "row 1 col {c}");
        }
        // Spec eq. 1074 row 1 col 16..31.
        let row1_col16_31 = [62, 59, 56, 52, 48, 45, 41, 37, 33, 28, 24, 20, 15, 11, 7, 2];
        for (c, &expect) in row1_col16_31.iter().enumerate() {
            assert_eq!(m[64 + 16 + c], expect, "row 1 col {}", 16 + c);
        }
    }

    /// Length mismatch on the input buffer.
    #[test]
    fn rejects_wrong_buffer_len() {
        let mut coeffs = vec![0i32; 5];
        let err = inverse_transform(&mut coeffs, 4, 4, false).unwrap_err();
        assert!(format!("{err}").contains("buffer len"));
    }

    /// 32x32 zero coefficients yield zero output.
    #[test]
    fn inverse_transform_zero_32x32() {
        let mut coeffs = vec![0i32; 1024];
        inverse_transform(&mut coeffs, 32, 32, false).unwrap();
        assert!(coeffs.iter().all(|&v| v == 0));
    }

    /// 32x32 DC-only at (0,0) → top-left output equals 64 * 64 * dc =
    /// 4096 (no renorm here; dequant adds the bit-depth shift).
    #[test]
    fn inverse_transform_dc_only_32x32() {
        let mut coeffs = vec![0i32; 1024];
        coeffs[0] = 1;
        inverse_transform(&mut coeffs, 32, 32, false).unwrap();
        assert_eq!(coeffs[0], 4096);
    }
}
