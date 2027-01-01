//! Run with cargo test --release --test interpolation -- --ignored --nocapture.

use oxideav_evc::inter::{
    MotionVector, RefPictureView, interpolate_chroma_block_main, interpolate_luma_block_main,
};
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "local throughput measurement"]
fn interpolation_throughput() {
    let plane: Vec<_> = (0..1920u32 * 1080)
        .map(|i| ((i.wrapping_mul(1_000_003) >> 9) & 1023) as u16)
        .collect();
    let frame = RefPictureView {
        y: &plane,
        cb: &plane,
        cr: &plane,
        width: 1920,
        height: 1080,
        y_stride: 1920,
        c_stride: 960,
        chroma_format_idc: 1,
    };
    for size in [8, 16, 64, 128] {
        let mut out = vec![0; size * size];
        let blocks = 12_000_000 / out.len();
        for (path, dx, dy) in [
            ("integer", 0, 0),
            ("horizontal", 4, 0),
            ("vertical", 0, 4),
            ("both", 4, 12),
            ("chroma", 8, 24),
            ("border", 7, 8),
        ] {
            let now = Instant::now();
            let mut sum = 0i64;
            for i in 0..blocks {
                let (x, y) = if path == "border" {
                    (-2, -4)
                } else {
                    (24 + (i % 200) as i32, 16 + (i % 300) as i32)
                };
                let mv = MotionVector { x: dx, y: dy };
                if path == "chroma" {
                    interpolate_chroma_block_main(
                        black_box(frame),
                        1,
                        x,
                        y,
                        mv,
                        size,
                        size,
                        10,
                        &mut out,
                    )
                    .unwrap();
                } else {
                    interpolate_luma_block_main(
                        black_box(frame),
                        x,
                        y,
                        mv,
                        size,
                        size,
                        10,
                        &mut out,
                    )
                    .unwrap();
                }
                sum += i64::from(black_box(&out)[i % out.len()]);
            }
            let ns = now.elapsed().as_secs_f64() * 1e9 / (blocks * out.len()) as f64;
            eprintln!("{size:>3} {path:<10} {ns:6.3} ns/sample  checksum {sum}");
        }
    }
}
