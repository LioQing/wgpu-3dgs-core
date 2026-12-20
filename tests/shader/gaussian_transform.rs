use pollster::FutureExt;
use wgpu_3dgs_core::{
    BufferWrapper, ComputeBundleBuilder, GaussianDisplayMode, GaussianMaxStdDev, GaussianShDegree,
    GaussianTransformBuffer, GaussianTransformPod,
};

use crate::{common::TestContext, inline_wesl_pkg};

const TEST_PACKAGE: wesl::package::StaticPackage = inline_wesl_pkg!(
    use [&wgpu_3dgs_core::shader::PACKAGE],

    "test_gaussian_transform":
    import wgpu_3dgs_core::gaussian_transform::{
        GaussianTransform,
        gaussian_display_mode_splat,
        gaussian_display_mode_ellipse,
        gaussian_display_mode_point,
        gaussian_transform_display_mode,
        gaussian_transform_sh_deg,
        gaussian_transform_no_sh0,
        gaussian_transform_max_std_dev,
    };

    const_assert gaussian_display_mode_splat == 0u;
    const_assert gaussian_display_mode_ellipse == 1u;
    const_assert gaussian_display_mode_point == 2u;

    struct Output {
        display_mode: u32,
        sh_deg: u32,
        no_sh0: u32,
        max_std_dev: f32,
    }

    @group(0) @binding(0)
    var<uniform> transform: GaussianTransform;

    @group(0) @binding(1)
    var<storage, read_write> output: Output;

    override workgroup_size: u32;

    @compute @workgroup_size(workgroup_size)
    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        let index = id.x;

        if index >= 1 {
            return;
        }

        output.display_mode = gaussian_transform_display_mode(transform.flags);
        output.sh_deg = gaussian_transform_sh_deg(transform.flags);
        output.no_sh0 = select(0u, 1u, gaussian_transform_no_sh0(transform.flags));
        output.max_std_dev = gaussian_transform_max_std_dev(transform.flags);
    }
);

const TEST_PACKAGE_BIND_GROUP_LAYOUT: wgpu::BindGroupLayoutDescriptor<'static> =
    wgpu::BindGroupLayoutDescriptor {
        label: Some("Test Package Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    };

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Output {
    display_mode: u32,
    sh_deg: u32,
    no_sh0: u32,
    max_std_dev: f32,
}

#[test]
fn test_gaussian_transform_wesl_functions_should_return_correct_values() {
    let ctx = TestContext::new();

    let display_mode = GaussianDisplayMode::Ellipse;
    let sh_deg = GaussianShDegree::new(4).expect("new");
    let no_sh0 = true;
    let max_std_dev = GaussianMaxStdDev::new(3.0).unwrap();
    let transform = GaussianTransformPod::new(1.0, display_mode, sh_deg, no_sh0, max_std_dev);

    let transform_buffer = GaussianTransformBuffer::new(&ctx.device);
    transform_buffer.update_with_pod(&ctx.queue, &transform);

    let output_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: std::mem::size_of::<Output>() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bundle = ComputeBundleBuilder::new()
        .bind_group_layout(&TEST_PACKAGE_BIND_GROUP_LAYOUT)
        .resolver({
            let mut resolver = wesl::resolver::PackageResolver::new();
            resolver.add_package(&TEST_PACKAGE);
            resolver.add_package(&wgpu_3dgs_core::shader::PACKAGE);
            resolver
        })
        .main_shader("test_gaussian_transform".parse().expect("parse"))
        .entry_point("main")
        .build(
            &ctx.device,
            [[
                transform_buffer.buffer().as_entire_binding(),
                output_buffer.as_entire_binding(),
            ]],
        )
        .expect("build");

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Test Command Encoder"),
        });

    bundle.dispatch(&mut encoder, 1);

    ctx.queue.submit(Some(encoder.finish()));

    let downloaded = output_buffer
        .download::<Output>(&ctx.device, &ctx.queue)
        .block_on()
        .expect("download")[0];

    assert_eq!(downloaded.display_mode, display_mode as u32);
    assert_eq!(downloaded.sh_deg, sh_deg.get() as u32);
    assert_eq!(downloaded.no_sh0, no_sh0 as u32);
    assert!(
        (downloaded.max_std_dev - max_std_dev.get()).abs() < 1e-6,
        " left: {}\nright: {}",
        downloaded.max_std_dev,
        max_std_dev.get(),
    );
}
