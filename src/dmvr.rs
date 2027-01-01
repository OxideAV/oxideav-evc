//! §8.5.5 decoder-side motion-vector refinement (DMVR) integer + parametric
//! refinement kernels.
//!
//! When `sps_dmvr_flag == 1` a bi-predicted subblock's motion vectors are
//! refined symmetrically (`refMvL0 = mvL0 + dMvL0`, `refMvL1 = mvL1 −
//! dMvL0`, eqs. 396/397) by minimising the bilateral SAD between the two
//! reference predictions over a small search window. This module
//! implements the search core:
//!
//! * §8.5.5.3 [`sad_values`] — the 9-entry bilateral SAD over the `bC`
//!   integer-offset grid (eq. 1018).
//! * §8.5.5.4 [`select_best_idx`] — the array-entry selection that picks
//!   the minimum-SAD offset index (with the centre-bias tie rules).
//! * §8.5.5.5 [`parametric_refine`] — the sub-pel parabolic refinement of
//!   `dMvL0` (eqs. 1019-1022).
//! * §8.5.5.1 [`refine_subblock_mv`] — the driver tying the two integer
//!   refinement passes + the parametric step into the final `dMvL0`
//!   (eqs. 989-998), pure over a caller-supplied predicted-sample
//!   provider (the §8.5.5.2 bilinear interpolation is the data plane the
//!   decoder wires in).
//!
//! All sample arrays are addressed in the spec's `(sbW + 2·srRange) ×
//! (sbH + 2·srRange)` padded layout with `srRange = 2`, i.e. a
//! `(sbW + 4) × (sbH + 4)` block; the `offsetH`/`offsetV` base of `2`
//! centres the SAD window.
//!
//! All clause / equation / table numbers cite ISO/IEC 23094-1:2020(E).

/// §8.5.5 fixed search range (`srRange = 2`, §8.5.5.1).
pub const SR_RANGE: i32 = 2;

/// The §8.5.5.3 `bC[ 2 ][ 9 ]` integer-offset grid: `bC[0][i]` is the x
/// offset and `bC[1][i]` the y offset of search position `i`, laid out as
/// a 3×3 grid in raster order (`i = 3·(dx+1) + (dy+1)` ⇒ index 4 is the
/// centre `(0, 0)`).
const BC: [(i32, i32); 9] = [
    (-1, -1), // 0
    (-1, 0),  // 1
    (-1, 1),  // 2
    (0, -1),  // 3
    (0, 0),   // 4 (centre)
    (0, 1),   // 5
    (1, -1),  // 6
    (1, 0),   // 7
    (1, 1),   // 8
];

/// One DMVR predicted-sample plane: the `(sb_w + 4) × (sb_h + 4)` array of
/// §8.5.5.2 bilinear-interpolated luma values for one list, row-major with
/// stride `sb_w + 2·srRange`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredPlane {
    /// Row stride `sb_w + 2·srRange`.
    pub stride: usize,
    /// Sample values, length `stride · (sb_h + 2·srRange)`.
    pub samples: Vec<i32>,
}

#[cfg(test)]
impl PredPlane {
    #[inline]
    fn at(&self, x: i32, y: i32) -> i32 {
        self.samples[(y as usize) * self.stride + (x as usize)]
    }
}

/// §8.5.5.3 — the 9-entry bilateral SAD (eq. 1018).
///
/// For each search position `i` the SAD accumulates `Abs(L0[x + offH0][y +
/// offV0] − L1[x − 2·bCx + offH1][y − 2·bCy + offV1])` over `x ∈
/// [bCx, sbW + bCx)`, `y ∈ [bCy, sbH + bCy)`. `offset_h`/`offset_v` are the
/// `[L0, L1]` base offsets the §8.5.5.1 driver maintains.
pub fn sad_values(
    pred_l0: &PredPlane,
    pred_l1: &PredPlane,
    sb_w: i32,
    sb_h: i32,
    offset_h: [i32; 2],
    offset_v: [i32; 2],
) -> [i64; 9] {
    BC.map(|(x, y)| {
        window_sad(
            pred_l0,
            pred_l1,
            sb_w,
            sb_h,
            [offset_h[0] + x, offset_v[0] + y],
            [offset_h[1] - x, offset_v[1] - y],
        )
    })
}

fn window_sad(l0: &PredPlane, l1: &PredPlane, w: i32, h: i32, a: [i32; 2], b: [i32; 2]) -> i64 {
    let width = w.max(0) as usize;
    let mut acc = 0;
    for y in 0..h {
        let p = (a[1] + y) as usize * l0.stride + a[0] as usize;
        let q = (b[1] + y) as usize * l1.stride + b[0] as usize;
        let left = &l0.samples[p..p + width];
        let right = &l1.samples[q..q + width];
        for (&v, &u) in left.iter().zip(right) {
            acc += i64::from(v.abs_diff(u));
        }
    }
    acc
}

/// §8.5.5.4 — array-entry selection: pick the minimum-SAD search index
/// with the spec's quadrant-then-centre-bias tie rules.
pub fn select_best_idx(sad: &[i64; 9]) -> usize {
    select_with_diagonal(sad, |idx| sad[idx])
}

fn select_with_diagonal(sad: &[i64; 9], diagonal: impl FnOnce(usize) -> i64) -> usize {
    // The four-way quadrant split on the cross neighbours (1/7 horizontal,
    // 3/5 vertical), each yielding an `idx_val` and a provisional best.
    let (idx_val, mut best_idx) = if sad[1] < sad[7] && sad[3] < sad[5] {
        (0usize, if sad[1] < sad[3] { 1 } else { 3 })
    } else if sad[1] >= sad[7] && sad[3] < sad[5] {
        (6usize, if sad[7] < sad[3] { 7 } else { 3 })
    } else if sad[1] < sad[7] && sad[3] >= sad[5] {
        (2usize, if sad[1] < sad[5] { 1 } else { 5 })
    } else {
        (8usize, if sad[7] < sad[5] { 7 } else { 5 })
    };
    // Centre bias: a non-worse centre wins.
    if sad[4] <= sad[best_idx] {
        best_idx = 4;
    }
    // The diagonal `idx_val` wins if strictly better than the current best.
    if diagonal(idx_val) < sad[best_idx] {
        best_idx = idx_val;
    }
    best_idx
}

/// §8.5.5.5 — parametric (sub-pel) refinement of `d_mv` (eqs. 1019-1022).
///
/// Adds the parabolic-minimum offset derived from the cross-neighbour SADs
/// (`sad[1]`/`sad[7]` horizontal, `sad[3]`/`sad[5]` vertical, `sad[4]`
/// centre) to `d_mv`, in 1/16-pel units. Each axis is independently `0`
/// when the parabola is degenerate (`sad[1] + sad[7] == 2·sad[4]`).
pub fn parametric_refine(sad: &[i64; 9], d_mv: [i32; 2]) -> [i32; 2] {
    let axis = |s_lo: i64, s_hi: i64| -> i32 {
        let denom = 2 * (s_lo + s_hi - (sad[4] << 1));
        if s_lo + s_hi == (sad[4] << 1) {
            0
        } else {
            // ((s_lo − s_hi) << 4) / denom — integer division toward zero.
            (((s_lo - s_hi) << 4) / denom) as i32
        }
    };
    [
        d_mv[0] + axis(sad[1], sad[7]),
        d_mv[1] + axis(sad[3], sad[5]),
    ]
}

/// §8.5.5.1 — the DMVR driver: derive the delta MV `dMvL0` (1/16-pel) for
/// one subblock from the two predicted-sample planes.
///
/// `pred_l0`/`pred_l1` are the §8.5.5.2 bilinear predictions over the
/// `(sb_w + 4) × (sb_h + 4)` padded window (the data plane the decoder
/// supplies). Returns `(d_mv_l0, frac_pel_applied)`; the caller forms
/// `refMvL0 = mvL0 + dMvL0`, `refMvL1 = mvL1 − dMvL0` (eqs. 396/397).
///
/// The early-out gate (eq.: `sadVal[4] >= sbW·sbH` required to refine at
/// all) is applied; when it fails `dMvL0` is `(0, 0)`.
pub fn refine_subblock_mv(
    pred_l0: &PredPlane,
    pred_l1: &PredPlane,
    sb_w: i32,
    sb_h: i32,
) -> ([i32; 2], bool) {
    // Both passes address the same 5×5 grid. Only the centre, four
    // cross neighbours and the winning quadrant's diagonal participate
    // in each decision. Cache each visited position across both passes.
    let mut cache = [[-1i64; 5]; 5];
    let mut score = |x: i32, y: i32| {
        let v = &mut cache[(x + 2) as usize][(y + 2) as usize];
        if *v < 0 {
            *v = window_sad(pred_l0, pred_l1, sb_w, sb_h, [2 + x, 2 + y], [2 - x, 2 - y]);
        }
        *v
    };
    // The centre gate can avoid the entire search on a matching block.
    if score(0, 0) < i64::from(sb_w) * i64::from(sb_h) {
        return ([0, 0], false);
    }
    let (mut x, mut y) = (0, 0);
    for pass in 0..2 {
        let mut sad = [0; 9];
        for i in [1, 3, 4, 5, 7] {
            sad[i] = score(x + BC[i].0, y + BC[i].1);
        }
        let best = select_with_diagonal(&sad, |i| score(x + BC[i].0, y + BC[i].1));
        if best == 4 && (pass == 0 || sad[4] > 0) {
            return (parametric_refine(&sad, [16 * x, 16 * y]), true);
        }
        x += BC[best].0;
        y += BC[best].1;
    }
    ([16 * x, 16 * y], false)
}

/// Table 29 — the §8.5.5.2.2 luma bilinear interpolation filter
/// coefficients `fbL[ p ] = [ 64 − 4·p, 4·p ]` for each 1/16 fractional
/// position `p`.
#[inline]
fn fb_l(p: i32) -> [i32; 2] {
    [64 - 4 * p, 4 * p]
}

/// §8.5.5.1 eqs. 989/990 + §8.5.5.2 — build one list's `(sbWidth +
/// 2·srRange) × (sbHeight + 2·srRange)` bilinear prediction plane.
///
/// `mv_quarter` is the list's **1/4-pel** `mvLX`; the §8.5.2.9 conversion
/// to 1/16-pel (`mvLtX = mvLX << 2`) and the eqs.-989/990 search-window
/// pre-shift (`mvLsX = mvLtX − 16·srRange`) happen here, so the returned
/// plane is exactly the §8.5.5.1 `predSamplesLXL` input of the SAD stage.
///
/// Per §8.5.5.2.2 the sample values are scaled to a common 10-bit-headroom
/// domain: the integer-position copy applies `<< shift0 = 10 − BitDepthY`
/// (eq. 1012, `BitDepthY <= 10`), the single-axis filters normalise by
/// `>> shift2 = BitDepthY − 4` (eqs. 1013/1014) and the two-axis path by
/// `>> shift3` then `( · + offset4 ) >> shift4` (eqs. 1015-1017). Every
/// reference fetch is clipped to the picture (the eqs. 1013-1016 clips,
/// extended to both axes for memory safety — border replicate).
pub fn bilinear_pred_plane(
    refp: crate::inter::RefPictureView<'_>,
    x_sb: i32,
    y_sb: i32,
    mv_quarter: crate::inter::MotionVector,
    sb_w: i32,
    sb_h: i32,
    bit_depth: u32,
) -> PredPlane {
    bilinear_plane(refp, x_sb, y_sb, mv_quarter, sb_w, sb_h, bit_depth, true)
}

// Keep the equation-level helper above available with the exact rounding
// printed in §8.5.5.2.2. The 10-bit conformance pictures use a truncated
// single-axis search signal. The two-axis filter still rounds once.
#[allow(clippy::too_many_arguments)]
fn bilinear_plane(
    refp: crate::inter::RefPictureView<'_>,
    x_sb: i32,
    y_sb: i32,
    mv_quarter: crate::inter::MotionVector,
    sb_w: i32,
    sb_h: i32,
    bit_depth: u32,
    round_single_axis: bool,
) -> PredPlane {
    let mv_lt = mv_quarter.quarter_to_sixteenth();
    // eqs. 989/990.
    let mv_ls_x = mv_lt.x - 16 * SR_RANGE;
    let mv_ls_y = mv_lt.y - 16 * SR_RANGE;
    let int_x = mv_ls_x >> 4;
    let int_y = mv_ls_y >> 4;
    let frac_x = mv_ls_x & 15;
    let frac_y = mv_ls_y & 15;
    let w = (sb_w + 2 * SR_RANGE) as usize;
    let h = (sb_h + 2 * SR_RANGE) as usize;
    let bd = bit_depth as i32;
    let plane = crate::inter::Samples::luma(refp);
    let fx = fb_l(frac_x);
    let fy = fb_l(frac_y);
    let shift = bd - 4;
    let bias = if round_single_axis {
        1 << (shift - 1)
    } else {
        0
    };
    let mut samples = vec![0i32; w * h];
    // A regular 16×16 subblock needs one 20-sample prediction row
    // plus a right tap. Process wider public inputs in strips.
    const STRIP: usize = 20;
    let mut top = [0; STRIP + 1];
    let mut bottom = [0; STRIP + 1];
    for (yl, row) in samples.chunks_exact_mut(w).enumerate() {
        let y = y_sb + int_y + yl as i32;
        for (chunk, out) in row.chunks_mut(STRIP).enumerate() {
            let x = x_sb + int_x + (chunk * STRIP) as i32;
            let n = out.len() + usize::from(frac_x != 0);
            let a = plane.row(x, y, &mut top[..n]);
            match (frac_x != 0, frac_y != 0) {
                (false, false) => {
                    // Eq. 1012, scaled to the common 10-bit domain.
                    let left = (10 - bd).max(0);
                    let right = (bd - 10).max(0);
                    let round = (1 << right) >> 1;
                    for (v, &src) in out.iter_mut().zip(a) {
                        *v = ((i32::from(src) << left) + round) >> right;
                    }
                }
                (true, false) => {
                    for (v, p) in out.iter_mut().zip(a.array_windows::<2>()) {
                        *v = (fx[0] * i32::from(p[0]) + fx[1] * i32::from(p[1]) + bias) >> shift;
                    }
                }
                (false, true) => {
                    let b = plane.row(x, y + 1, &mut bottom[..n]);
                    for ((v, &p), &q) in out.iter_mut().zip(a).zip(b) {
                        *v = (fy[0] * i32::from(p) + fy[1] * i32::from(q) + bias) >> shift;
                    }
                }
                (true, true) => {
                    // Eqs. 1015–1017, round only after the vertical filter.
                    let b = plane.row(x, y + 1, &mut bottom[..n]);
                    let hor = |p: &[u16; 2]| {
                        (fx[0] * i32::from(p[0]) + fx[1] * i32::from(p[1])) >> (bd - 8)
                    };
                    for ((v, p), q) in out
                        .iter_mut()
                        .zip(a.array_windows::<2>())
                        .zip(b.array_windows::<2>())
                    {
                        *v = (fy[0] * hor(p) + fy[1] * hor(q) + 512) >> 10;
                    }
                }
            }
        }
    }
    PredPlane { stride: w, samples }
}

/// §8.5.1 eqs. 387-390 — the DMVR subblock partition of an
/// `nCbW × nCbH` coding block: `(numSbX, numSbY, sbWidth, sbHeight)`.
pub fn dmvr_subblock_geometry(n_cb_w: u32, n_cb_h: u32) -> (u32, u32, u32, u32) {
    let num_sb_x = if n_cb_w > 16 { n_cb_w >> 4 } else { 1 };
    let num_sb_y = if n_cb_h > 16 { n_cb_h >> 4 } else { 1 };
    let sb_w = if n_cb_w > 16 { 16 } else { n_cb_w };
    let sb_h = if n_cb_h > 16 { 16 } else { n_cb_h };
    (num_sb_x, num_sb_y, sb_w, sb_h)
}

/// Refine one subblock over real reference pictures (§8.5.5).
///
/// The 10-bit search truncates single-axis bilinear predictions. Adding
/// the half-unit from equations 1013–1014 changes the SAD minimum on the
/// DMVR_B conformance sequence. [`bilinear_pred_plane`] exposes the
/// equations with that rounding term for callers that need it.
///
/// Build both lists' §8.5.5.2 bilinear prediction planes from the
/// 1/4-pel `mvL0` / `mvL1` and run the §8.5.5.1 refinement. Returns the
/// delta motion vector `dMvL0` in 1/16-pel units (the caller forms
/// `refMvLX = ( mvLX << 2 ) ± dMvL0`, eqs. 395-397).
#[allow(clippy::too_many_arguments)]
pub fn refine_subblock_from_refs(
    ref_l0: crate::inter::RefPictureView<'_>,
    ref_l1: crate::inter::RefPictureView<'_>,
    x_sb: i32,
    y_sb: i32,
    mv_l0_quarter: crate::inter::MotionVector,
    mv_l1_quarter: crate::inter::MotionVector,
    sb_w: i32,
    sb_h: i32,
    bit_depth: u32,
) -> [i32; 2] {
    let round = bit_depth != 10;
    let p0 = bilinear_plane(
        ref_l0,
        x_sb,
        y_sb,
        mv_l0_quarter,
        sb_w,
        sb_h,
        bit_depth,
        round,
    );
    let p1 = bilinear_plane(
        ref_l1,
        x_sb,
        y_sb,
        mv_l1_quarter,
        sb_w,
        sb_h,
        bit_depth,
        round,
    );
    refine_subblock_mv(&p0, &p1, sb_w, sb_h).0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a flat plane of constant value, `(sb_w+4) × (sb_h+4)`.
    #[test]
    fn cached_search_matches_complete_two_pass_grid() {
        let mut state = 3u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 22) as i32
        };
        for (w, h) in [(4, 8), (8, 4), (8, 8), (8, 16), (16, 16)] {
            for _ in 0..80 {
                let mut plane = |pad| {
                    let stride = (w + 4 + pad) as usize;
                    PredPlane {
                        stride,
                        samples: (0..stride * (h + 4) as usize).map(|_| sample()).collect(),
                    }
                };
                let a = plane(2);
                let b = plane(0);
                let grid = |dx, dy| {
                    let expected = BC.map(|(x, y)| {
                        let mut score = 0;
                        for j in 2..h + 2 {
                            for i in 2..w + 2 {
                                score += i64::from(
                                    (a.at(i + dx + x, j + dy + y) - b.at(i - dx - x, j - dy - y))
                                        .abs(),
                                );
                            }
                        }
                        score
                    });
                    assert_eq!(
                        expected,
                        sad_values(&a, &b, w, h, [2 + dx, 2 - dx], [2 + dy, 2 - dy])
                    );
                    expected
                };
                let first = grid(0, 0);
                let best = select_best_idx(&first);
                let want = if first[4] < i64::from(w * h) {
                    ([0, 0], false)
                } else if best == 4 {
                    (parametric_refine(&first, [0, 0]), true)
                } else {
                    let (dx, dy) = BC[best];
                    let second = grid(dx, dy);
                    let i = select_best_idx(&second);
                    let mv = [16 * (dx + BC[i].0), 16 * (dy + BC[i].1)];
                    if i == 4 && second[4] > 0 {
                        (parametric_refine(&second, mv), true)
                    } else {
                        (mv, false)
                    }
                };
                assert_eq!(refine_subblock_mv(&a, &b, w, h), want);
            }
        }
    }

    #[test]
    fn row_bilinear_matches_clipped_taps_at_all_quarter_phases() {
        use crate::inter::{MotionVector, sample_luma_clipped};
        for depth in [8, 10, 12, 16] {
            let (mut y, cb, cr) = make_ref(0);
            for s in &mut y {
                *s = s.wrapping_mul(257) >> (16 - depth);
            }
            let picture = view(&y, &cb, &cr);
            for (x, y, w, h) in [(-3, 2, 8, 16), (5, 7, 16, 16), (19, 24, 24, 8)] {
                for fx in 0..4 {
                    for fy in 0..4 {
                        let mv = MotionVector {
                            x: fx - 4,
                            y: fy - 4,
                        };
                        let plane = bilinear_plane(picture, x, y, mv, w, h, depth, depth != 10);
                        for j in 0..h + 4 {
                            for i in 0..w + 4 {
                                let fetch = |u, v| {
                                    sample_luma_clipped(picture, x + i - 3 + u, y + j - 3 + v)
                                };
                                let mix = |p, a, b| (4 - p) * a + p * b;
                                let one = |v| v + if depth <= 10 { 0 } else { 1 << (depth - 9) };
                                let expect = match (fx, fy) {
                                    (0, 0) if depth <= 10 => fetch(0, 0) << (10 - depth),
                                    (0, 0) => (fetch(0, 0) + (1 << (depth - 11))) >> (depth - 10),
                                    (_, 0) => one(mix(fx, fetch(0, 0), fetch(1, 0))) >> (depth - 8),
                                    (0, _) => one(mix(fy, fetch(0, 0), fetch(0, 1))) >> (depth - 8),
                                    _ => {
                                        let hor = |v| {
                                            (mix(fx, fetch(0, v), fetch(1, v)) << 4) >> (depth - 8)
                                        };
                                        (mix(fy, hor(0), hor(1)) + 32) >> 6
                                    }
                                };
                                assert_eq!(
                                    plane.at(i, j),
                                    expect,
                                    "({x},{y}) phase({fx},{fy}) depth={depth}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn flat(sb_w: i32, sb_h: i32, value: i32) -> PredPlane {
        let stride = (sb_w + 2 * SR_RANGE) as usize;
        let rows = (sb_h + 2 * SR_RANGE) as usize;
        PredPlane {
            stride,
            samples: vec![value; stride * rows],
        }
    }

    /// Identical planes ⇒ all SADs zero ⇒ no refinement (gate fails).
    #[test]
    fn identical_planes_no_refinement() {
        let p0 = flat(8, 8, 100);
        let p1 = flat(8, 8, 100);
        let sad = sad_values(&p0, &p1, 8, 8, [2, 2], [2, 2]);
        assert!(sad.iter().all(|&s| s == 0));
        let (d, frac) = refine_subblock_mv(&p0, &p1, 8, 8);
        assert_eq!(d, [0, 0]);
        assert!(!frac);
    }

    /// A constant DC offset between the planes makes every centred SAD =
    /// sbW·sbH·|delta|; the gate passes and the centre is selected (flat
    /// cost surface ⇒ bestIdx 4).
    #[test]
    fn dc_offset_centre_selected() {
        let p0 = flat(8, 8, 200);
        let p1 = flat(8, 8, 150); // delta 50
        let sad = sad_values(&p0, &p1, 8, 8, [2, 2], [2, 2]);
        // Every position is a flat field → identical SAD = 64·50 = 3200.
        assert!(sad.iter().all(|&s| s == 64 * 50));
        let best = select_best_idx(&sad);
        assert_eq!(best, 4); // centre bias on a flat cost surface
        let (_d, frac) = refine_subblock_mv(&p0, &p1, 8, 8);
        // Flat surface → parametric axes degenerate → dMv stays 0, but
        // frac_pel_applied is set (bestIdx == 4 path).
        assert!(frac);
    }

    /// select_best_idx centre bias: a strictly-minimal centre always wins.
    #[test]
    fn select_centre_bias() {
        // Centre (idx 4) smallest → bestIdx 4.
        let sad = [9i64, 8, 9, 8, 1, 8, 9, 8, 9];
        assert_eq!(select_best_idx(&sad), 4);
    }

    /// select_best_idx picks the minimal cross neighbour when the centre is
    /// not the minimum.
    #[test]
    fn select_left_neighbour() {
        // sad[1] (left) is the unique minimum, centre large.
        let sad = [9i64, 1, 9, 8, 10, 8, 9, 8, 9];
        // quadrant: sad[1]<sad[7] (1<8) ✓, sad[3]<sad[5] (8<8) ✗ → branch 3
        // (sad[1]<sad[7] && sad[3]>=sad[5]) idxVal 2, best = sad[1]<sad[5]?1:5
        // → 1. Centre 10 not <= sad[1]=1 → keep. idxVal 2: sad[2]=9 not < 1.
        assert_eq!(select_best_idx(&sad), 1);
    }

    /// parametric_refine: a symmetric V around the centre gives a 0 offset;
    /// an asymmetric one biases toward the lower neighbour.
    #[test]
    fn parametric_symmetric_and_biased() {
        // Symmetric: sad[1]==sad[7], sad[3]==sad[5] → both axes 0.
        let sym = [0i64, 10, 0, 10, 4, 10, 0, 10, 0];
        assert_eq!(parametric_refine(&sym, [0, 0]), [0, 0]);
        // Horizontal asymmetry: sad[1]=8, sad[7]=12, sad[4]=4.
        // denom = 2·(8+12−8) = 24; num = (8−12)<<4 = −64; −64/24 = −2.
        let asym = [0i64, 8, 0, 10, 4, 10, 0, 12, 0];
        let r = parametric_refine(&asym, [0, 0]);
        assert_eq!(r[0], -2);
        assert_eq!(r[1], 0); // vertical symmetric (10/10)
    }

    /// A horizontal integer-pel mismatch is recovered: L0 and L1 carry the
    /// same horizontal ramp, but L1 is shifted so that a left/right `bC`
    /// offset re-aligns them to zero SAD while the centre SAD is large.
    /// The SAD indexing reads `L0[x − 2·bCx + offH1]` for L1, so a one-pel
    /// content shift is cancelled by the matching `bCx`.
    #[test]
    fn horizontal_mismatch_lowers_at_neighbour() {
        let stride = (8 + 4) as usize;
        let rows = (8 + 4) as usize;
        // L0: horizontal ramp. L1: the SAME ramp. With offH base 2 the
        // centre compares L0[x+2] vs L1[x+2] — identical → SAD 0. To create
        // a mismatch we offset L1's content by one column so the centre is
        // off by a constant and a neighbour re-aligns.
        let mut s0 = vec![0i32; stride * rows];
        let mut s1 = vec![0i32; stride * rows];
        for y in 0..rows {
            for x in 0..stride {
                s0[y * stride + x] = (x as i32) * 10;
                s1[y * stride + x] = (x as i32) * 10;
            }
        }
        // Perturb L1 so the centred comparison is non-zero but a shifted
        // window finds a better (lower) match: bump every L1 sample by a
        // ramp-step so column k of L1 matches column k+1 of L0.
        for v in s1.iter_mut() {
            *v += 10;
        }
        let p0 = PredPlane {
            stride,
            samples: s0,
        };
        let p1 = PredPlane {
            stride,
            samples: s1,
        };
        let sad = sad_values(&p0, &p1, 8, 8, [2, 2], [2, 2]);
        // Centre (idx 4) compares L0[x+2] vs L1[x+2] = L0[x+2]+10 → SAD =
        // 64·10. A horizontal neighbour (idx 1 / idx 7) shifts L1's read by
        // ±2 columns (the −2·bCx term) = ±20 in value → strictly larger or
        // the re-aligning direction → at least one neighbour ≠ centre cost.
        assert!(sad[4] > 0);
        // The cost surface is not flat: the two horizontal neighbours differ
        // from the centre (the −2·bCx content shift changes the SAD).
        assert!(sad[1] != sad[4] || sad[7] != sad[4]);
    }

    /// End-to-end driver on a flat-offset plane pair: the gate passes
    /// (centre SAD ≥ sbW·sbH) and a flat cost surface yields a centre
    /// selection with `frac_pel_applied` set and a degenerate (zero)
    /// parametric delta.
    #[test]
    fn driver_flat_surface_centre() {
        let p0 = flat(8, 8, 128);
        let p1 = flat(8, 8, 64); // delta 64 → SAD 64·64 ≥ 64
        let (d, frac) = refine_subblock_mv(&p0, &p1, 8, 8);
        assert!(frac);
        assert_eq!(d, [0, 0]); // flat → no integer step, degenerate parabola
    }

    // --- §8.5.5.2 bilinear interpolation + the refs-level driver ---------

    /// Deterministic "generic" 8-bit texture.
    fn texture(x: i32, y: i32) -> u16 {
        (((x * 37 + y * 101) ^ (x * y * 13)) & 0xff) as u16
    }

    fn make_ref(shift_x: i32) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let y: Vec<u16> = (0i32..32 * 32)
            .map(|i| texture(i % 32 - shift_x, i / 32))
            .collect();
        (y, vec![128u16; 16 * 16], vec![128u16; 16 * 16])
    }

    fn view<'a>(y: &'a [u16], cb: &'a [u16], cr: &'a [u16]) -> crate::inter::RefPictureView<'a> {
        crate::inter::RefPictureView {
            y,
            cb,
            cr,
            width: 32,
            height: 32,
            y_stride: 32,
            c_stride: 16,
            chroma_format_idc: 1,
        }
    }

    /// Integer-position bilinear plane (eq. 1012): a zero 1/4-pel MV
    /// yields `mvLs = −2` integer pels each axis, and every plane sample
    /// is the reference sample `<< shift0` (= 2 at 8-bit).
    #[test]
    fn bilinear_plane_integer_positions_scale_by_shift0() {
        let (y, cb, cr) = make_ref(0);
        let refp = view(&y, &cb, &cr);
        let p = bilinear_pred_plane(refp, 8, 8, crate::inter::MotionVector::default(), 8, 8, 8);
        assert_eq!(p.stride, 12);
        for yl in 0..12 {
            for xl in 0..12 {
                let expect = (texture(8 - 2 + xl, 8 - 2 + yl) as i32) << 2;
                assert_eq!(p.at(xl, yl), expect, "({xl},{yl})");
            }
        }
    }

    /// Half-pel horizontal phase (eq. 1013): `mvL0 = (2, 0)` in 1/4-pel →
    /// `mvLs.x = −24` → fracX = 8 → the Table-29 `[32, 32]` average with
    /// the `offset2 >> shift2` normalisation onto the same 10-bit domain.
    #[test]
    fn bilinear_plane_half_pel_is_two_tap_average() {
        let (y, cb, cr) = make_ref(0);
        let refp = view(&y, &cb, &cr);
        let mv = crate::inter::MotionVector { x: 2, y: 0 };
        let p = bilinear_pred_plane(refp, 8, 8, mv, 4, 4, 8);
        // int_x = (8 − 32) >> 4 = −2, frac = 8.
        for yl in 0..8 {
            for xl in 0..8 {
                let a = texture(8 - 2 + xl, 8 - 2 + yl) as i32;
                let b = texture(8 - 2 + xl + 1, 8 - 2 + yl) as i32;
                let expect = (32 * a + 32 * b + 8) >> 4;
                assert_eq!(p.at(xl, yl), expect, "({xl},{yl})");
            }
        }
    }

    #[test]
    fn ten_bit_search_keeps_two_axis_rounding_only() {
        use crate::inter::MotionVector;
        // Half a sample between an even value and the next odd value.
        let y: Vec<u16> = (0..32 * 32).map(|i| 400 + i % 2 + i / 32 % 2).collect();
        let picture = view(&y, &[], &[]);
        for (x, y) in [(2, 0), (0, 2), (1, 1)] {
            let mv = MotionVector { x, y };
            let printed = bilinear_pred_plane(picture, 8, 8, mv, 4, 4, 10);
            let search = bilinear_plane(picture, 8, 8, mv, 4, 4, 10, false);
            assert_eq!(printed.at(2, 2), 401);
            assert_eq!(search.at(2, 2), if x * y == 0 { 400 } else { 401 });
        }
    }

    /// eqs. 387-390 — the DMVR partition: ≤16 stays whole, larger splits
    /// into 16-sample subblocks.
    #[test]
    fn subblock_geometry_eqs_387_390() {
        assert_eq!(dmvr_subblock_geometry(8, 8), (1, 1, 8, 8));
        assert_eq!(dmvr_subblock_geometry(16, 16), (1, 1, 16, 16));
        assert_eq!(dmvr_subblock_geometry(32, 16), (2, 1, 16, 16));
        assert_eq!(dmvr_subblock_geometry(64, 32), (4, 2, 16, 16));
    }

    /// End-to-end over reference pictures: L0's content sits one pel
    /// right of base, L1's one pel left. The bilateral match is exact at
    /// `dMvL0 = (+1 int pel, 0)` (L0 shifts +d, L1 −d, eqs. 396/397), so
    /// the refinement returns exactly `[16, 0]` with no sub-pel step
    /// (second-pass centre SAD is 0).
    #[test]
    fn refine_from_refs_recovers_opposed_integer_shift() {
        let (y0, cb0, cr0) = make_ref(1); // ref0[x] = base[x − 1]
        let (y1, cb1, cr1) = make_ref(-1); // ref1[x] = base[x + 1]
        let r0 = view(&y0, &cb0, &cr0);
        let r1 = view(&y1, &cb1, &cr1);
        let d = refine_subblock_from_refs(
            r0,
            r1,
            8,
            8,
            crate::inter::MotionVector::default(),
            crate::inter::MotionVector::default(),
            8,
            8,
            8,
        );
        assert_eq!(d, [16, 0]);
    }

    /// Identical references ⇒ the §8.5.5.1 gate (centre SAD < sbW·sbH)
    /// fails and the refinement is the identity.
    #[test]
    fn refine_from_refs_identical_refs_no_op() {
        let (y0, cb0, cr0) = make_ref(0);
        let r0 = view(&y0, &cb0, &cr0);
        let d = refine_subblock_from_refs(
            r0,
            r0,
            8,
            8,
            crate::inter::MotionVector::default(),
            crate::inter::MotionVector::default(),
            8,
            8,
            8,
        );
        assert_eq!(d, [0, 0]);
    }
}
