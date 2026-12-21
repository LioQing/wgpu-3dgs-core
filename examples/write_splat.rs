//! This example generates a SPLAT file containing 3 hardcoded Gaussians.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example write-splat -- "path/to/output.splat" [batch_size]
//! ```
//! Omit `batch_size` to write normally, or provide a non-zero number of items per
//! step to print writing progress.

use std::{io::BufWriter, num::NonZeroUsize};

use glam::*;
use wgpu_3dgs_core::{self as gs, BatchWrite, WriteIterGaussian};

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/output.splat".to_string());

    let batch_size = std::env::args().nth(2).map(|size| {
        size.parse::<NonZeroUsize>()
            .expect("batch_size must be a non-zero integer")
    });

    // SPLAT stores only degree-0 color, so there are no higher SH coefficients.
    let gaussians: [gs::Gaussian<gs::ShDegree0>; 3] = [
        gs::Gaussian {
            rot: Quat::from_axis_angle((Vec3::X + Vec3::Y / 2.0 + Vec3::Z).normalize(), 0.5),
            pos: Vec3::ZERO,
            scale: Vec3::new(0.5, 1.0, 0.75),
            color: Vec4::new(1.0, 0.0, 0.0, 1.0),
            sh: [],
        },
        gs::Gaussian {
            rot: Quat::from_axis_angle((Vec3::X + Vec3::Z / 3.0).normalize(), 0.3),
            pos: Vec3::new(0.0, 8.0, 4.0),
            scale: Vec3::new(1.0, 1.9, 0.75),
            color: Vec4::new(0.0, 1.0, 0.0, 1.0),
            sh: [],
        },
        gs::Gaussian {
            rot: Quat::from_axis_angle((Vec3::X - Vec3::Z).normalize(), 0.2),
            pos: Vec3::new(4.0, 0.0, 6.0),
            scale: Vec3::new(1.0, 1.1, 0.8),
            color: Vec4::new(0.0, 0.0, 1.0, 1.0),
            sh: [],
        },
    ];

    let gaussians = gs::SplatGaussians::from_gaussians(gaussians).expect("degree-0 gaussians");

    println!("Writing {} gaussians to {}", gaussians.len(), model_path);

    if let Some(batch_size) = batch_size {
        let file = std::fs::File::create(&model_path).expect("create SPLAT file");
        let mut writer = gs::SplatBatchWriter::new(BufWriter::new(file), &gaussians);

        while !writer.progress().done {
            let progress = writer.step(batch_size).expect("write SPLAT batch");
            println!(
                "Writing {}: {}/{}",
                progress.phase, progress.completed_units, progress.total_units,
            );
        }

        writer.finish().expect("finish SPLAT writing");
    } else {
        gaussians
            .write_to_file(&model_path)
            .expect("write SPLAT file");
    }
}
