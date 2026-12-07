//! Cross-vendor Vulkan/SPIR-V compute shader backend for Intel, AMD, and NVIDIA GPUs.

use std::path::Path;

pub const CRATE_NAME: &str = "forge-backend-vulkan";

#[derive(Debug, Clone)]
pub struct VulkanProbe {
    pub dri_render_present: bool,
    pub loader_present: bool,
    pub ready_for_kernels: bool,
    pub detail: String,
}

/// Probe whether a DRM/DRI render node (`/dev/dri/renderD128`) and Vulkan loader (`libvulkan.so.1`)
/// are visible inside the current runtime/container.
pub fn probe() -> VulkanProbe {
    let dri_render_present = Path::new("/dev/dri/renderD128").exists();
    let loader_present = [
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
    ]
    .iter()
    .any(|p| Path::new(p).exists());

    let detail = if dri_render_present && loader_present {
        "Vulkan loader + /dev/dri/renderD128 detected".to_owned()
    } else if loader_present {
        "libvulkan.so.1 present, but /dev/dri/renderD128 not passed into container".to_owned()
    } else {
        "No Vulkan device or loader detected".to_owned()
    };

    VulkanProbe {
        dri_render_present,
        loader_present,
        ready_for_kernels: dri_render_present && loader_present,
        detail,
    }
}
