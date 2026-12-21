use std::{
    io::{BufReader, ErrorKind},
    num::NonZeroUsize,
};

use glam::{Quat, Vec3, Vec4};
use wgpu_3dgs_core::{
    AnyGaussian, BatchRead, BatchWrite, Gaussian, GaussianStream, Gaussians, GaussiansBatchReader,
    GaussiansBatchWriter, GaussiansSource, GaussiansStream, IterGaussian, IteratorGaussianExt,
    ReadIterGaussian, ShDegree0, ShDegree3, SplatGaussianStream, SplatGaussians,
};

const RECORD: [u8; 32] = [
    0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 64, 64, // position (1, -2, 3)
    0, 0, 0, 63, 0, 0, 128, 62, 0, 0, 0, 64, // scale (0.5, 0.25, 2)
    0, 64, 255, 128, // RGBA
    192, 64, 192, 64, // WXYZ (0.5, -0.5, 0.5, -0.5)
];

#[test]
fn test_splat_record_should_round_trip_as_degree_zero() {
    let model = Gaussians::read_from(&mut RECORD.as_slice(), GaussiansSource::Splat).unwrap();
    assert_eq!(model.source(), GaussiansSource::Splat);
    assert_eq!(model.sh_degree().get(), 0);
    assert_eq!(model.iter_gaussian().len(), 1);
    let g = Gaussian::<ShDegree0> {
        pos: Vec3::new(1.0, -2.0, 3.0),
        scale: Vec3::new(0.5, 0.25, 2.0),
        color: Vec4::new(0.0, 64.0, 255.0, 128.0) / 255.0,
        rot: Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
        sh: [],
    };
    assert_eq!(model.iter_gaussian().next(), Some(AnyGaussian::Zero(g)));
    let encoded = [g]
        .into_iter()
        .collect_gaussians(GaussiansSource::Splat)
        .unwrap();
    assert_eq!(model, encoded);
    let mut bytes = Vec::new();
    encoded.write_to(&mut bytes).unwrap();
    assert_eq!(bytes, RECORD);
    assert_eq!(model.clone().into_ply().unwrap().sh_degree, 0);
    assert_eq!(model.clone().into_spz().unwrap().sh_degree().get(), 0);
    assert_eq!(
        model.into_splat().unwrap(),
        Gaussians::from(vec![g]).into_splat().unwrap()
    );
    let high = g.convert_sh_degree::<ShDegree3>();
    assert!(Gaussians::from(vec![high]).into_splat().is_err());
    assert!(
        SplatGaussians::from_gaussians([AnyGaussian::Zero(g), AnyGaussian::Three(high)]).is_err()
    );
}

#[test]
fn test_splat_stream_should_report_total_only_after_eof() {
    let stream = GaussiansStream::new(
        BufReader::with_capacity(3, RECORD.as_slice()),
        GaussiansSource::Splat,
    )
    .unwrap();
    let mut typed = stream.into_typed::<ShDegree0>().unwrap();
    assert_eq!(typed.total_gaussians(), usize::MAX);
    let g = typed.next().unwrap().unwrap();
    assert_eq!(typed.progress().completed_units, 1);
    assert!(!typed.progress().done);
    assert_eq!(typed.total_gaussians(), usize::MAX);
    assert!(typed.next().is_none());
    assert!(typed.progress().done);
    assert_eq!(typed.total_gaussians(), 1);
    let mut stream = GaussiansStream::new(RECORD.as_slice(), GaussiansSource::Splat).unwrap();
    assert_eq!(stream.next().unwrap().unwrap(), AnyGaussian::Zero(g));
    assert!(stream.into_typed::<ShDegree3>().is_err());
}

#[test]
fn test_splat_batch_round_trip_should_preserve_packed_bytes() {
    let mut bytes = RECORD.repeat(2);
    bytes[60..].fill(128);
    let mut reader = GaussiansBatchReader::new(bytes.as_slice(), GaussiansSource::Splat).unwrap();
    let one = NonZeroUsize::MIN;
    assert_eq!(reader.step(one).unwrap().completed_units, 1);
    assert_eq!(reader.step(one).unwrap().completed_units, 2);
    assert!(reader.step(one).unwrap().done);
    assert_eq!(reader.progress().total_units, 2);
    let model = reader.finish().unwrap();
    let last = model
        .iter_gaussian()
        .last()
        .unwrap()
        .try_typed::<ShDegree0>()
        .unwrap();
    assert_eq!(last.rot, Quat::IDENTITY);
    let mut writer = GaussiansBatchWriter::new(Vec::new(), &model).unwrap();
    assert_eq!(writer.progress().total_units, 2);
    assert!(!writer.step(one).unwrap().done);
    assert!(writer.step(one).unwrap().done);
    assert_eq!(writer.finish().unwrap(), bytes);
}

#[test]
fn test_splat_read_when_input_is_empty_should_return_empty_model() {
    let empty = SplatGaussians::read_from(&mut &[][..]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.sh_degree().get(), 0);
}

#[test]
fn test_splat_read_when_record_is_truncated_should_return_unexpected_eof() {
    for len in 1..32 {
        let bytes = &RECORD.repeat(2)[..32 + len];
        assert_eq!(
            SplatGaussians::read_from(&mut &bytes[..])
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
        let mut stream = SplatGaussianStream::new(bytes);
        let mut records = Vec::new();
        assert_eq!(
            stream
                .next_batch(NonZeroUsize::MAX, &mut records)
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
        assert_eq!(records.len(), 1);
        assert!(stream.next().is_none());
        assert!(!stream.progress().done);
    }
}
