//! Device creation for the V3D.
//!
//! wgpu always enables Vulkan's `robustBufferAccess` when the driver has it, and Mesa's v3dv then
//! wraps every buffer load/store in a bounds check (3 extra QPU instructions each). The planner
//! only emits in-bounds accesses, so by default the device is created by hand with that feature
//! off and handed to wgpu. `YVK_ROBUST=1` goes back to the plain wgpu path.
use anyhow::{Context, Result};
use ash::vk;

pub fn open_device(ad: &wgpu::Adapter, features: wgpu::Features) -> Result<(wgpu::Device, wgpu::Queue)> {
    let desc = wgpu::DeviceDescriptor { required_limits: ad.limits(), required_features: features, ..Default::default() };
    if std::env::var("YVK_ROBUST").map(|v| v != "0").unwrap_or(false) {
        return Ok(pollster::block_on(ad.request_device(&desc))?);
    }
    unsafe {
        let open = {
            let hal = ad.as_hal::<wgpu::hal::api::Vulkan>().context("not a Vulkan adapter")?;
            let exts = hal.required_device_extensions(features);
            let mut phd = hal.physical_device_features(&exts, features);
            let prio = [1.0f32];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
            let ext_ptrs: Vec<_> = exts.iter().map(|s| s.as_ptr()).collect();
            let mut info = phd.add_to_device_create(vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&ext_ptrs));
            let mut core = *info.p_enabled_features;
            core.robust_buffer_access = vk::FALSE;
            info.p_enabled_features = &core;
            let raw = hal.shared_instance().raw_instance().create_device(hal.raw_physical_device(), &info, None).context("vkCreateDevice")?;
            hal.device_from_raw(raw, None, &exts, features, &desc.required_limits, &desc.memory_hints, 0, 0)?
        };
        Ok(ad.create_device_from_hal(open, &desc)?)
    }
}
