# 3D Gaussian Splatting Library

...written in Rust using [wgpu](https://wgpu.rs/).

[![Crates.io](https://img.shields.io/crates/v/wgpu-3dgs-core)](https://crates.io/crates/wgpu-3dgs-core)
[![Docs.rs](https://img.shields.io/docsrs/wgpu-3dgs-core)](https://docs.rs/wgpu-3dgs-core/latest/wgpu_3dgs_core)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FLioQing%2Fwgpu-3dgs-core%2Frefs%2Fheads%2Fmaster%2Fcoverage%2Fbadge.json)](https://github.com/LioQing/wgpu-3dgs-core/tree/master/coverage)
[![License](https://img.shields.io/crates/l/wgpu-3dgs-core)](https://crates.io/crates/wgpu-3dgs-core)

## Overview

This is the backbone of [wgpu-3dgs-viewer](https://crates.io/crates/wgpu-3dgs-viewer) and [wgpu-3dgs-editor](https://crates.io/crates/wgpu-3dgs-editor).

This library provides helper functions and abstractions for working with 3D Gaussian Splatting, including:

- Reading and writing PLY, SPZ, and SPLAT files containing 3D Gaussian data.
- Configuring Gaussian structures for loading into GPU buffers.
- Utilities for creating and managing GPU resources related to 3D Gaussian Splatting.
- Compute pipeline abstractions for processing 3D Gaussian data on the GPU.

## Examples

See the [examples](https://github.com/LioQing/wgpu-3dgs-core/tree/master/examples) directory for usage examples.

### SPLAT

The [`.splat` format](https://github.com/antimatter15/splat/blob/main/convert.py) stores 32 bytes per Gaussian with no header. Each record contains little-endian float32 position and linear scale vectors, RGBA bytes, and a quantized WXYZ quaternion. Reading and writing a packed model preserves record order and bytes.

```no_run
use wgpu_3dgs_core::{Gaussians, GaussiansSource, IterGaussian, ShDegree0, SplatGaussians, WriteIterGaussian};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let model = Gaussians::read_from_file("model.ply", GaussiansSource::Ply)?;
let degree_zero = model.iter_gaussian().map(|g| g.convert_sh_degree::<ShDegree0>());
SplatGaussians::from_gaussians(degree_zero)?.write_to_file("model.splat")?;

let splats = Gaussians::read_from_file("model.splat", GaussiansSource::Splat)?;
assert_eq!(splats.sh_degree().get(), 0);
# Ok(())
# }
```

For degree-0 models, use `model.into_splat()?` directly. Higher degrees require explicit conversion as shown above because SPLAT cannot store view-dependent color.

`GaussiansBatchReader` and `GaussiansStream` report zero for unknown SPLAT totals until EOF. Use `progress().done` to check completion. When a batch ends exactly on the final record, one more read detects EOF. A partial record returns `UnexpectedEof`. `GaussiansBatchWriter` knows the total from the start.
