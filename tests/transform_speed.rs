//! Run with cargo test --release --test transform_speed -- --ignored --nocapture.
use oxideav_evc::transform::inverse_transform_ats;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "local throughput measurement"]
fn inverse_blocks() {
    for (w, h, kind) in [
        (2, 2, 0),
        (4, 4, 0),
        (8, 8, 0),
        (16, 8, 0),
        (16, 16, 0),
        (32, 32, 0),
        (64, 64, 0),
        (8, 16, 1),
        (32, 32, 2),
    ] {
        for (name, active) in [
            ("dc", 1),
            ("sparse", (w.min(h) / 2).min(4)),
            ("dense", w.max(h)),
        ] {
            let src: Vec<i32> = (0..w * h)
                .map(|i| {
                    if i % w < active && i / w < active {
                        ((i * 359 + 21) % 8192) as i32 - 4096
                    } else {
                        0
                    }
                })
                .collect();
            let mut block = src.clone();
            let mut timings = Vec::new();
            let reps = 500_000 / (w * h);
            for _ in 0..7 {
                let start = Instant::now();
                for _ in 0..reps {
                    block.copy_from_slice(black_box(&src));
                    inverse_transform_ats(&mut block, w, h, kind, kind, true).unwrap();
                    black_box(&block);
                }
                timings.push(start.elapsed().as_nanos() as f64 / reps as f64);
            }
            timings.sort_by(f64::total_cmp);
            println!(
                "transform {w}x{h} type={kind} {name} {:.1} ns/block",
                timings[3]
            );
        }
    }
}
