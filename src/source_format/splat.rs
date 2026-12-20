use std::{
    io::{self, BufRead, Write},
    num::NonZeroUsize,
};

use glam::{Quat, Vec3, Vec4};

use crate::{
    AnyGaussian, BatchProgress, BatchRead, BatchWrite, Gaussian, GaussianShDegree, GaussianStream,
    IterGaussian, ReadIterGaussian, ShDegree, ShDegreeMismatchError, ToAnyGaussian,
    WriteIterGaussian,
};

/// A 32-byte record in the [SPLAT format](https://github.com/antimatter15/splat/blob/main/convert.py).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SplatGaussian {
    pub pos: Vec3,
    /// Linear scales along the three local axes.
    pub scale: Vec3,
    /// RGBA bytes.
    pub color: [u8; 4],
    /// Quaternion in WXYZ order, centered at 128.
    pub rot: [u8; 4],
}

impl SplatGaussian {
    // Convert between native and little-endian float storage in either direction.
    fn swap_if_big_endian(self) -> Self {
        #[cfg(target_endian = "big")]
        {
            let swap = |x: f32| f32::from_bits(x.to_bits().swap_bytes());
            return Self {
                pos: self.pos.map(swap),
                scale: self.scale.map(swap),
                ..self
            };
        }
        #[cfg(target_endian = "little")]
        self
    }
}

impl<D: ShDegree> Gaussian<D> {
    /// Decode a SPLAT record into degree-0 storage.
    pub fn from_splat(splat: &SplatGaussian) -> Result<Self, ShDegreeMismatchError> {
        if D::DEGREE != 0 {
            return Err(ShDegreeMismatchError {
                actual_degree: 0,
                expected_degree: D::DEGREE,
            });
        }
        let [w, x, y, z] = splat.rot.map(|c| c as f32 - 128.0);
        let rot = Quat::from_xyzw(x, y, z, w);
        Ok(Self {
            pos: splat.pos,
            scale: splat.scale,
            color: Vec4::from_array(splat.color.map(|c| c as f32 / 255.0)),
            rot: if rot.length_squared() == 0.0 {
                Quat::IDENTITY
            } else {
                rot.normalize()
            },
            sh: bytemuck::Zeroable::zeroed(),
        })
    }

    /// Quantize degree-0 color and rotation into a SPLAT record.
    pub fn to_splat(&self) -> Result<SplatGaussian, ShDegreeMismatchError> {
        SplatGaussians::check_degree(D::DEGREE)?;
        let [x, y, z, w] = self.rot.normalize().to_array();
        Ok(SplatGaussian {
            pos: self.pos,
            scale: self.scale,
            color: self.color.to_array().map(|c| (c * 255.0).round() as u8),
            rot: [w, x, y, z].map(|c| (c * 128.0 + 128.0).round() as u8),
        })
    }
}

impl AnyGaussian {
    pub fn from_splat(splat: &SplatGaussian) -> Self {
        Self::Zero(Gaussian::from_splat(splat).expect("SPLAT has degree 0"))
    }

    pub fn to_splat(&self) -> Result<SplatGaussian, ShDegreeMismatchError> {
        match self {
            Self::Zero(g) => g.to_splat(),
            _ => Err(ShDegreeMismatchError {
                actual_degree: self.sh_degree().get(),
                expected_degree: 0,
            }),
        }
    }
}

/// Headerless SPLAT records in file order.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SplatGaussians {
    pub gaussians: Vec<SplatGaussian>,
}

impl SplatGaussians {
    pub(crate) fn check_degree(actual_degree: u8) -> Result<(), ShDegreeMismatchError> {
        if actual_degree != 0 {
            return Err(ShDegreeMismatchError {
                actual_degree,
                expected_degree: 0,
            });
        }
        Ok(())
    }

    pub fn from_gaussians<T: ToAnyGaussian>(
        gaussians: impl IntoIterator<Item = T>,
    ) -> Result<Self, ShDegreeMismatchError> {
        if let Some(degree) = T::SH_DEGREE {
            Self::check_degree(degree)?;
        }
        let gaussians = gaussians
            .into_iter()
            .map(|g| g.to_any_gaussian().to_splat())
            .collect::<Result<_, _>>()?;
        Ok(Self { gaussians })
    }

    pub fn len(&self) -> usize {
        self.gaussians.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gaussians.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &SplatGaussian> {
        self.gaussians.iter()
    }

    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = &mut SplatGaussian> {
        self.gaussians.iter_mut()
    }
}

impl IterGaussian for SplatGaussians {
    type Gaussian = AnyGaussian;

    fn sh_degree(&self) -> GaussianShDegree {
        GaussianShDegree::new(0).unwrap()
    }

    fn iter_gaussian(&self) -> impl ExactSizeIterator<Item = AnyGaussian> + '_ {
        self.iter().map(AnyGaussian::from_splat)
    }
}

impl ReadIterGaussian for SplatGaussians {
    fn read_from(reader: &mut impl BufRead) -> io::Result<Self> {
        Ok(Self {
            gaussians: SplatGaussianStream::new(reader).collect::<io::Result<_>>()?,
        })
    }
}

impl WriteIterGaussian for SplatGaussians {
    fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        let mut writer = SplatBatchWriter::new(writer, self);
        writer.step(NonZeroUsize::MAX)?;
        writer.finish()?;
        Ok(())
    }
}

fn progress(completed: usize, total: Option<usize>) -> BatchProgress {
    BatchProgress {
        phase: "splat",
        completed_in_phase: completed,
        total_in_phase: total.unwrap_or(0),
        completed_units: completed,
        total_units: total.unwrap_or(0),
        done: total == Some(completed),
    }
}

/// Streams records without reading ahead. A final call after the last record detects EOF.
pub struct SplatGaussianStream<R: BufRead> {
    reader: R,
    read: usize,
    done: bool,
    failed: bool,
}

impl<R: BufRead> SplatGaussianStream<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            read: 0,
            done: false,
            failed: false,
        }
    }

    fn read_record(&mut self) -> io::Result<Option<SplatGaussian>> {
        loop {
            match self.reader.fill_buf() {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Ok([]) => return Ok(None),
                Ok(_) => break,
                Err(e) => return Err(e),
            }
        }
        let mut record = <SplatGaussian as bytemuck::Zeroable>::zeroed();
        self.reader
            .read_exact(bytemuck::bytes_of_mut(&mut record))?;
        Ok(Some(record.swap_if_big_endian()))
    }
}

impl<R: BufRead> Iterator for SplatGaussianStream<R> {
    type Item = io::Result<SplatGaussian>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.failed {
            return None;
        }
        match self.read_record() {
            Ok(Some(record)) => {
                self.read += 1;
                Some(Ok(record))
            }
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.failed = true;
                Some(Err(e))
            }
        }
    }
}

impl<R: BufRead> GaussianStream for SplatGaussianStream<R> {
    type Gaussian = SplatGaussian;

    fn total_gaussians(&self) -> usize {
        self.progress().total_units
    }

    fn progress(&self) -> BatchProgress {
        progress(self.read, self.done.then_some(self.read))
    }
}

/// Incremental SPLAT reader retaining all records until completion.
pub struct SplatBatchReader<R: BufRead> {
    stream: SplatGaussianStream<R>,
    model: SplatGaussians,
}

impl<R: BufRead> SplatBatchReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            stream: SplatGaussianStream::new(reader),
            model: SplatGaussians::default(),
        }
    }
}

impl<R: BufRead> BatchRead for SplatBatchReader<R> {
    type Model = SplatGaussians;

    fn progress(&self) -> BatchProgress {
        self.stream.progress()
    }

    fn step(&mut self, max_items: NonZeroUsize) -> io::Result<BatchProgress> {
        self.stream
            .next_batch(max_items, &mut self.model.gaussians)?;
        Ok(self.progress())
    }

    fn finish(self) -> io::Result<Self::Model> {
        if !self.progress().done {
            return Err(super::batch::incomplete());
        }
        Ok(self.model)
    }
}

/// Incremental SPLAT writer in model order.
pub struct SplatBatchWriter<'a, W: Write> {
    writer: W,
    model: &'a SplatGaussians,
    written: usize,
}

impl<'a, W: Write> SplatBatchWriter<'a, W> {
    pub fn new(writer: W, model: &'a SplatGaussians) -> Self {
        Self {
            writer,
            model,
            written: 0,
        }
    }
}

impl<W: Write> BatchWrite for SplatBatchWriter<'_, W> {
    type Writer = W;

    fn progress(&self) -> BatchProgress {
        progress(self.written, Some(self.model.len()))
    }

    fn step(&mut self, max_items: NonZeroUsize) -> io::Result<BatchProgress> {
        for record in self.model.gaussians[self.written..]
            .iter()
            .take(max_items.get())
        {
            self.writer
                .write_all(bytemuck::bytes_of(&record.swap_if_big_endian()))?;
            self.written += 1;
        }
        Ok(self.progress())
    }

    fn finish(mut self) -> io::Result<W> {
        if !self.progress().done {
            return Err(super::batch::incomplete());
        }
        self.writer.flush()?;
        Ok(self.writer)
    }
}
