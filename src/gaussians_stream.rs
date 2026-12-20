use std::io::{self, BufRead};

use crate::{
    AnyGaussian, BatchProgress, Gaussian, GaussianShDegree, GaussianStream, GaussiansSource,
    PlyGaussianStream, ShDegree, ShDegreeMismatchError, SplatGaussianStream,
};

enum SourceStream<R: BufRead> {
    Ply(Box<PlyGaussianStream<R>>),
    Splat(SplatGaussianStream<R>),
}

impl<R: BufRead> SourceStream<R> {
    fn progress(&self) -> BatchProgress {
        match self {
            Self::Ply(stream) => stream.progress(),
            Self::Splat(stream) => stream.progress(),
        }
    }
}

/// Stream that delivers unified [`Gaussian`] values from PLY or SPLAT.
///
/// SPZ stores separate field arrays and cannot deliver individual Gaussians early.
pub struct GaussiansStream<R: BufRead> {
    stream: SourceStream<R>,
}

impl<R: BufRead> GaussiansStream<R> {
    /// Source storage degree, available before reading any records.
    pub fn sh_degree(&self) -> GaussianShDegree {
        GaussianShDegree::new(match &self.stream {
            SourceStream::Ply(stream) => stream.header().sh_degree,
            SourceStream::Splat(_) => 0,
        })
        .unwrap()
    }

    /// Check the source degree, then stream exact-size typed native values.
    pub fn into_typed<D: ShDegree>(
        self,
    ) -> Result<TypedGaussiansStream<D, R>, ShDegreeMismatchError> {
        if self.sh_degree().get() != D::DEGREE {
            return Err(ShDegreeMismatchError {
                actual_degree: self.sh_degree().get(),
                expected_degree: D::DEGREE,
            });
        }

        Ok(TypedGaussiansStream {
            stream: self.stream,
            degree: std::marker::PhantomData,
        })
    }

    /// Open a PLY or SPLAT source for streaming. Other sources return `InvalidInput`.
    pub fn new(reader: R, source: GaussiansSource) -> io::Result<Self> {
        match source {
            GaussiansSource::Ply => Ok(Self {
                stream: SourceStream::Ply(Box::new(PlyGaussianStream::new(reader)?)),
            }),
            GaussiansSource::Splat => Ok(Self {
                stream: SourceStream::Splat(SplatGaussianStream::new(reader)),
            }),
            _ => Err(std::io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cannot stream {source:?} Gaussians"),
            )),
        }
    }
}

impl<R: BufRead> Iterator for GaussiansStream<R> {
    type Item = io::Result<AnyGaussian>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.stream {
            SourceStream::Ply(stream) => stream.next().map(|result| {
                result.and_then(|pod| {
                    AnyGaussian::from_ply(&pod)
                        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
                })
            }),
            SourceStream::Splat(stream) => stream
                .next()
                .map(|result| result.map(|g| AnyGaussian::from_splat(&g))),
        }
    }
}

impl<R: BufRead> GaussianStream for GaussiansStream<R> {
    type Gaussian = AnyGaussian;

    fn total_gaussians(&self) -> usize {
        self.progress().total_units
    }

    fn progress(&self) -> BatchProgress {
        self.stream.progress()
    }
}

/// A degree-checked PLY or SPLAT stream with compact, typed native Gaussian output.
pub struct TypedGaussiansStream<D: ShDegree, R: BufRead> {
    stream: SourceStream<R>,
    degree: std::marker::PhantomData<D>,
}

impl<D: ShDegree, R: BufRead> Iterator for TypedGaussiansStream<D, R> {
    type Item = io::Result<Gaussian<D>>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.stream {
            SourceStream::Ply(stream) => stream.next().map(|g| {
                g.and_then(|g| {
                    Gaussian::from_ply(&g)
                        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
                })
            }),
            SourceStream::Splat(stream) => stream.next().map(|result| {
                result.map(|g| Gaussian::from_splat(&g).expect("validated SPLAT degree"))
            }),
        }
    }
}

impl<D: ShDegree, R: BufRead> GaussianStream for TypedGaussiansStream<D, R> {
    type Gaussian = Gaussian<D>;

    fn total_gaussians(&self) -> usize {
        self.progress().total_units
    }

    fn progress(&self) -> BatchProgress {
        self.stream.progress()
    }
}
