//! Shader modules for the [`StaticPackage`] `wgpu-3dgs-core`.
//!
//! See the documentation of each module for details.

use wesl::package::{StaticPackage, StaticPackageModule};

/// The `wgpu-3dgs-core` [`StaticPackage`].
pub const PACKAGE: StaticPackage = StaticPackage {
    crate_name: "wgpu-3dgs-core",
    root: &MODULE,
    dependencies: &[],
};

/// The root module of the `wgpu-3dgs-core` package.
pub const MODULE: StaticPackageModule = StaticPackageModule {
    name: "wgpu_3dgs_core",
    source: "",
    submodules: &[
        &gaussian::MODULE,
        &gaussian_transform::MODULE,
        &model_transform::MODULE,
    ],
};

#[doc = concat!("```wgsl\n", include_str!("shader/gaussian.wesl"), "\n```")]
pub mod gaussian {
    use super::StaticPackageModule;

    pub const MODULE: StaticPackageModule = StaticPackageModule {
        name: "gaussian",
        source: include_str!("shader/gaussian.wesl"),
        submodules: &[],
    };
}

#[doc = concat!("```wgsl\n", include_str!("shader/gaussian_transform.wesl"), "\n```")]
pub mod gaussian_transform {
    use super::StaticPackageModule;

    pub const MODULE: StaticPackageModule = StaticPackageModule {
        name: "gaussian_transform",
        source: include_str!("shader/gaussian_transform.wesl"),
        submodules: &[],
    };
}

#[doc = concat!("```wgsl\n", include_str!("shader/model_transform.wesl"), "\n```")]
pub mod model_transform {
    use super::StaticPackageModule;

    pub const MODULE: StaticPackageModule = StaticPackageModule {
        name: "model_transform",
        source: include_str!("shader/model_transform.wesl"),
        submodules: &[],
    };
}
