//! This example streams SPLAT Gaussians and uploads each batch to a GPU buffer.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example stream-read-splat -- "path/to/input.splat" [batch_size]
//! ```
//! `batch_size` is the non-zero number of Gaussians read and uploaded per step
//! (defaults to 4096).

use std::{io::BufReader, num::NonZeroUsize};

use wgpu_3dgs_core::{self as gs, BufferWrapper, GaussianStream};

#[pollster::main]
async fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "examples/model.splat".to_string());

    let batch_size = std::env::args()
        .nth(2)
        .map(|size| {
            size.parse::<NonZeroUsize>()
                .expect("batch_size must be a non-zero integer")
        })
        .unwrap_or(NonZeroUsize::new(4096).unwrap());

    println!("Reading gaussians from {}", model_path);

    let file = std::fs::File::open(&model_path).expect("open SPLAT file");

    // SPLAT has no header. Size the GPU buffer from the fixed-length records.
    let bytes = file.metadata().expect("SPLAT file metadata").len();
    let record_size = size_of::<gs::SplatGaussian>() as u64;
    assert_eq!(bytes % record_size, 0, "truncated SPLAT record");
    let count = usize::try_from(bytes / record_size).expect("SPLAT record count");

    let mut stream = gs::GaussiansStream::new(BufReader::new(file), gs::GaussiansSource::Splat)
        .expect("SPLAT stream")
        .into_typed::<gs::ShDegree0>()
        .expect("SPLAT degree");

    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .expect("adapter");

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Device"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .expect("device");

    let gaussians_buffer = gs::GaussiansBuffer::<
        gs::PackedGaussian<gs::ShHalf<gs::ShDegree0>, gs::CovHalf>,
    >::new_empty(&device, count);

    let mut batch = Vec::new();

    while !stream.progress().done {
        batch.clear();
        let start = stream.progress().completed_units;

        if stream
            .next_batch(batch_size, &mut batch)
            .expect("read SPLAT batch")
            == 0
        {
            break;
        }

        gaussians_buffer
            .update_range(&queue, start, &batch)
            .expect("upload SPLAT batch");
        queue.submit([]);

        println!(
            "Reading splat: {}/{}",
            stream.progress().completed_units,
            count
        );
    }

    println!(
        "Loaded {} gaussians ({:.3} KB) into GPU buffer.",
        gaussians_buffer.len(),
        gaussians_buffer.buffer().size() as f32 / 1024.0,
    );
}
