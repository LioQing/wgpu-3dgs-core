use std::{
    io::{BufReader, ErrorKind},
    num::NonZeroUsize,
};

use assert_matches::assert_matches;
use glam::{Quat, Vec3, Vec4};
use wgpu_3dgs_core::{
    AnyGaussian, BatchRead, BatchWrite, Gaussian, GaussianShDegree, GaussianStream, Gaussians,
    GaussiansBatchReader, GaussiansBatchWriter, GaussiansFromIterError, GaussiansSource,
    GaussiansStream, IterGaussian, IteratorGaussianExt, ReadIterGaussian, ShDegree0, ShDegree3,
    ShDegreeMismatchError, SplatGaussianStream, SplatGaussians,
};

use crate::common::given;

const RECORD: [u8; 32] = [
    0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 64, 64, // position (1, -2, 3)
    0, 0, 0, 63, 0, 0, 128, 62, 0, 0, 0, 64, // scale (0.5, 0.25, 2)
    0, 64, 255, 128, // RGBA
    192, 64, 192, 64, // WXYZ (0.5, -0.5, 0.5, -0.5)
];

fn given_gaussian() -> Gaussian<ShDegree0> {
    Gaussian {
        pos: Vec3::new(1.0, -2.0, 3.0),
        scale: Vec3::new(0.5, 0.25, 2.0),
        color: Vec4::new(0.0, 64.0, 255.0, 128.0) / 255.0,
        rot: Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
        sh: [],
    }
}

#[test]
fn test_splat_record_should_round_trip_as_degree_zero() {
    let g = given_gaussian();
    let model = Gaussians::read_from(&mut RECORD.as_slice(), GaussiansSource::Splat).unwrap();

    assert_eq!(model.source(), GaussiansSource::Splat);
    assert_eq!(model.sh_degree().get(), 0);
    assert_eq!(model.iter_gaussian().len(), 1);
    assert_eq!(model.iter_gaussian().next(), Some(AnyGaussian::Zero(g)));

    let encoded = [g]
        .into_iter()
        .collect_gaussians(GaussiansSource::Splat)
        .unwrap();
    let mut bytes = Vec::new();
    encoded.write_to(&mut bytes).unwrap();

    assert_eq!(model, encoded);
    assert_eq!(bytes, RECORD);
}

#[test]
fn test_splat_file_round_trip_should_preserve_packed_rotation() {
    let mut packed = SplatGaussians::read_from(&mut RECORD.as_slice()).unwrap();
    packed.iter_mut().next().unwrap().rot = [128; 4];
    let model = Gaussians::from(packed);
    let path = given::temp_file_path(".splat");

    model.write_to_file(&path).unwrap();
    let read = Gaussians::read_from_file(&path, GaussiansSource::Splat).unwrap();

    assert_eq!(read.len(), 1);
    assert_eq!(read, model);
    assert_eq!(read.into_splat().unwrap().gaussians[0].rot, [128; 4]);
}

#[test]
fn test_splat_conversion_should_preserve_degree_zero() {
    let model = Gaussians::read_from(&mut RECORD.as_slice(), GaussiansSource::Splat).unwrap();

    assert_eq!(model.clone().into_ply().unwrap().sh_degree, 0);
    assert_eq!(model.clone().into_spz().unwrap().sh_degree().get(), 0);
    assert_eq!(
        model.into_splat().unwrap(),
        Gaussians::from(vec![given_gaussian()])
            .into_splat()
            .unwrap()
    );
}

#[test]
fn test_to_splat_should_round_and_clamp_color_and_normalize_rotation() {
    let g = Gaussian {
        color: Vec4::new(-0.1, 0.5, 1.1, 0.25),
        rot: Quat::from_xyzw(0.0, -3.0, 0.0, 4.0),
        ..given_gaussian()
    };

    let packed = g.to_splat().unwrap();

    assert_eq!(packed.color, [0, 128, 255, 64]);
    assert_eq!(packed.rot, [230, 128, 51, 128]);
}

#[test]
fn test_splat_conversion_when_degree_mismatches_should_report_both_degrees() {
    let g = given_gaussian();
    let high = g.convert_sh_degree::<ShDegree3>();
    let mismatch = ShDegreeMismatchError {
        actual_degree: 3,
        expected_degree: 0,
    };

    assert_eq!(high.to_splat().unwrap_err(), mismatch);
    assert_eq!(
        Gaussians::from(vec![high]).into_splat().unwrap_err(),
        mismatch
    );

    let mixed = [AnyGaussian::Zero(g), AnyGaussian::Three(high)];
    assert_eq!(SplatGaussians::from_gaussians(mixed).unwrap_err(), mismatch);

    let packed = g.to_splat().unwrap();
    assert_eq!(
        Gaussian::<ShDegree3>::from_splat(&packed).unwrap_err(),
        ShDegreeMismatchError {
            actual_degree: 0,
            expected_degree: 3,
        }
    );
}

#[test]
fn test_splat_collection_when_empty_should_check_declared_degree() {
    let model = std::iter::empty::<AnyGaussian>()
        .collect_gaussians(GaussiansSource::Splat)
        .unwrap();

    assert!(model.is_empty());
    assert_eq!(model.sh_degree().get(), 0);

    let typed = std::iter::empty::<Gaussian<ShDegree3>>().collect_gaussians(GaussiansSource::Splat);
    let explicit = Gaussians::from_gaussians_iter_with_sh_degree(
        std::iter::empty(),
        GaussiansSource::Splat,
        GaussianShDegree::new(3).unwrap(),
    );

    for result in [typed, explicit] {
        assert_matches!(
            result,
            Err(GaussiansFromIterError::ShDegreeMismatch(
                ShDegreeMismatchError {
                    actual_degree: 3,
                    expected_degree: 0,
                }
            ))
        );
    }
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
    assert_eq!(typed.progress().total_in_phase, usize::MAX);

    assert_eq!(typed.next().unwrap().unwrap(), given_gaussian());
    assert_eq!(typed.progress().completed_units, 1);
    assert!(!typed.progress().done);
    assert_eq!(typed.total_gaussians(), usize::MAX);

    assert!(typed.next().is_none());
    assert!(typed.progress().done);
    assert_eq!(typed.total_gaussians(), 1);
    assert_eq!(typed.progress().total_in_phase, 1);
}

#[test]
fn test_splat_stream_should_yield_only_degree_zero() {
    let mut stream = GaussiansStream::new(RECORD.as_slice(), GaussiansSource::Splat).unwrap();

    assert_eq!(stream.sh_degree().get(), 0);
    assert_eq!(
        stream.next().unwrap().unwrap(),
        AnyGaussian::Zero(given_gaussian())
    );
    assert!(stream.into_typed::<ShDegree3>().is_err());
}

#[test]
fn test_splat_batch_round_trip_should_preserve_packed_bytes() {
    let mut bytes = RECORD.repeat(2);
    bytes[60..].fill(128);
    let one = NonZeroUsize::MIN;

    let mut reader = GaussiansBatchReader::new(bytes.as_slice(), GaussiansSource::Splat).unwrap();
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
fn test_splat_batch_reader_when_eof_is_unconfirmed_should_reject_finish() {
    let mut reader = GaussiansBatchReader::new(RECORD.as_slice(), GaussiansSource::Splat).unwrap();

    let progress = reader.step(NonZeroUsize::MIN).unwrap();

    assert_eq!(progress.completed_units, 1);
    assert!(!progress.done);
    assert_eq!(
        reader.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
}

#[test]
fn test_splat_batch_writer_when_partially_written_should_reject_finish() {
    let bytes = RECORD.repeat(2);
    let model = Gaussians::read_from(&mut bytes.as_slice(), GaussiansSource::Splat).unwrap();
    let mut output = Vec::new();
    let mut writer = GaussiansBatchWriter::new(&mut output, &model).unwrap();

    let progress = writer.step(NonZeroUsize::MIN).unwrap();

    assert_eq!(progress.completed_units, 1);
    assert_eq!(
        writer.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(output, RECORD);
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
        let error = stream
            .next_batch(NonZeroUsize::MAX, &mut records)
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(records.len(), 1);
        assert!(stream.next().is_none());
        assert!(!stream.progress().done);
    }
}
