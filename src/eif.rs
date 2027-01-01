//! Enhanced interpolation for affine prediction (§8.5.4.4).
//!
//! When either subblock dimension is below eight, the decoder evaluates
//! motion per sample across the entire coding block. The ordinary affine
//! field is still needed by subsequent motion predictors.

use crate::affine::AffineModelParams;
use crate::inter::{
    MotionVector, RefPictureView, round_motion_vector, sample_chroma_clipped, sample_luma_clipped,
};

/// Motion limits in 1/32-sample units (§8.5.4.4.2). Move a constrained
/// window back inside the padded picture before saturating its endpoints.
fn limits(pos: i32, size: i32, extent: i32, centre: i32, clip: bool) -> [i32; 2] {
    let mut low = (-128 - pos) << 5;
    let mut high = (extent + 127 - pos - size) << 5;
    if clip {
        let radius = [128, 256, 544, 1120, 2272][size.ilog2() as usize - 3];
        low = low.max((centre - radius).min(high - 2 * radius));
        high = high.min(low + 2 * radius);
    }
    [low, high].map(|v| v.clamp(-(1 << 17), (1 << 17) - 1))
}

#[derive(Clone, Copy)]
pub(crate) struct EnhancedFilter {
    pub model: AffineModelParams,
    pub clip_mv: bool,
}

impl EnhancedFilter {
    pub fn predict(
        self,
        pic: RefPictureView<'_>,
        origin: [u32; 2],
        size: [usize; 2],
        component: u32,
        depth: u32,
        out: &mut [i32],
    ) {
        let [x0, y0] = origin.map(|n| n as i32);
        let [w, h] = size.map(|n| n as i32);
        let AffineModelParams {
            d_x,
            d_y,
            mv_base_scaled: base,
        } = self.model;
        let midpoint = |i: usize| base[i] + d_x[i] * (w / 2) + d_y[i] * (h / 2);
        let centre = round_motion_vector(
            MotionVector {
                x: midpoint(0),
                y: midpoint(1),
            },
            4,
            0,
        );

        // Derive the clipping window in luma units first. Subsampling
        // changes the base and limits but preserves the per-sample slopes.
        let (sx, sy) = match (component, pic.chroma_format_idc) {
            (0, _) => (1, 1),
            (_, 1) => (2, 2),
            (_, 2) => (2, 1),
            _ => (1, 1),
        };
        let [xmin, xmax] = limits(x0, w, pic.width as i32, centre.x, self.clip_mv).map(|v| v / sx);
        let [ymin, ymax] = limits(y0, h, pic.height as i32, centre.y, self.clip_mv).map(|v| v / sy);
        let (w, h) = ((w / sx) as usize, (h / sy) as usize);
        debug_assert_eq!(out.len(), w * h);
        let (x0, y0) = (x0 / sx, y0 / sy);
        let shift0 = depth - 8;
        let shift1 = 12 - shift0;
        let shift2 = depth.saturating_sub(11);
        let shift3 = 6 - shift2;
        let round = |v: i32, shift: u32| (v + ((1 << shift) >> 1)) >> shift;
        let sample = |x, y| {
            if component == 0 {
                sample_luma_clipped(pic, x, y)
            } else {
                sample_chroma_clipped(pic, component, x, y)
            }
        };

        // A one-sample halo around the block supplies both three-tap
        // passes. Retain just the last three horizontally filtered rows.
        let mut line = [0; 130];
        let mut rows = [[0; 128]; 3];
        for j in 0..h + 2 {
            let y = j as i32 - 1;
            let bx = base[0] / sx + d_y[0] * y;
            let by = base[1] / sy + d_y[1] * y;
            for (i, v) in line[..w + 2].iter_mut().enumerate() {
                let x = i as i32 - 1;
                let dx = ((bx + d_x[0] * x) >> 4).clamp(xmin, xmax);
                let dy = ((by + d_x[1] * x) >> 4).clamp(ymin, ymax);
                let (rx, ry) = (x0 + x + (dx >> 5), y0 + y + (dy >> 5));
                // Two linear weights sum to 64 in each direction. The
                // horizontal shift truncates, the vertical shift rounds.
                let (fx, fy) = ((dx & 31) * 2, (dy & 31) * 2);
                let horizontal = |r| (sample(rx, r) * (64 - fx) + sample(rx + 1, r) * fx) >> shift0;
                *v = round(horizontal(ry) * (64 - fy) + horizontal(ry + 1) * fy, shift1);
            }
            for i in 0..w {
                rows[j % 3][i] = round(10 * line[i + 1] - line[i] - line[i + 2], shift2);
            }
            if j >= 2 {
                let dst = &mut out[(j - 2) * w..(j - 1) * w];
                for (i, v) in dst.iter_mut().enumerate() {
                    let filtered =
                        10 * rows[(j - 1) % 3][i] - rows[(j - 2) % 3][i] - rows[j % 3][i];
                    *v = round(filtered, shift3).clamp(0, (1 << depth) - 1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view<'a>(y: &'a [u16], cb: &'a [u16], cr: &'a [u16]) -> RefPictureView<'a> {
        RefPictureView {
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

    fn filter() -> EnhancedFilter {
        EnhancedFilter {
            model: AffineModelParams {
                d_x: [0; 2],
                d_y: [0; 2],
                mv_base_scaled: [0; 2],
            },
            clip_mv: false,
        }
    }

    #[test]
    fn window_moves_as_a_unit_and_saturates() {
        assert_eq!(limits(16, 16, 64, 0, false), [-4608, 5088]);
        assert_eq!(limits(16, 16, 64, -5000, true), [-4608, -4096]);
        assert_eq!(limits(16, 16, 64, 5000, true), [4576, 5088]);
        assert_eq!(limits(16, 16, 64, -19, true), [-275, 237]);
        assert_eq!(limits(4096, 16, 8192, 0, false), [-131072, 131071]);
    }

    #[test]
    fn varying_motion_on_an_interior_ramp_preserves_the_gradient() {
        let y = (0..1024).map(|i| (i % 32) * 16).collect::<Vec<u16>>();
        let cb = (0..256).map(|i| (i % 16) * 16).collect::<Vec<u16>>();
        let cr = (0..256).map(|i| (i / 16) * 16).collect::<Vec<u16>>();
        let pic = view(&y, &cb, &cr);
        let mut f = filter();
        f.model.mv_base_scaled = [-256, 512];
        f.model.d_x = [32, 0];
        f.model.d_y = [0, -64];
        for c in 0..3 {
            let w = if c == 0 { 16 } else { 8 };
            let mut pred = vec![0; w * w];
            f.predict(pic, [8, 8], [16, 16], c, 10, &mut pred);
            for (i, sample) in pred.iter().enumerate() {
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                let expected = match c {
                    0 => 120 + 17 * x,
                    1 => 60 + 17 * x,
                    _ => 72 + 14 * y,
                };
                assert_eq!(*sample, expected, "plane {c} at ({x},{y})");
            }
        }
    }

    #[test]
    fn two_pass_enhancement_sharpens_an_impulse_and_clips_negative_taps() {
        let mut y = [0; 1024];
        y[9 * 32 + 10] = 128;
        let mut pred = [0; 64];
        filter().predict(view(&y, &[], &[]), [8, 8], [8, 8], 0, 8, &mut pred);
        assert_eq!(pred[10], 200);
        assert_eq!(pred[11], 0);
        assert_eq!(pred[3], 2);
        assert_eq!(pred.iter().sum::<i32>(), 208);
    }

    #[test]
    fn padded_corners_respect_intermediate_precision_at_every_depth() {
        for depth in 8..=16 {
            let max = ((1u32 << depth) - 1) as u16;
            let y = [max; 1024];
            let mut pred = [0; 1024];
            let mut f = filter();
            f.model.mv_base_scaled = [-513, 487];
            f.predict(view(&y, &[], &[]), [0, 0], [32, 32], 0, depth, &mut pred);
            // The horizontal bilinear pass keeps at most 14 significant bits.
            let loss = depth.saturating_sub(14);
            let expected = (i32::from(max) >> loss) << loss;
            assert!(pred.iter().all(|&p| p == expected), "depth {depth}");
        }
    }
}
