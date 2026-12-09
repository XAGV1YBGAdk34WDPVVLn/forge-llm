//! Vulkan device context, virtual-address `DeviceBuf` allocator, staging ring, and pinned host buffers.

use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::ptr;

use nk_backend::{DeviceBuf, PinnedBuf};
use nk_core::{NkError, Result};

use crate::vk_ffi::*;

#[derive(Debug, Clone)]
pub struct VkAlloc {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size: usize,
    pub host_ptr: Option<*mut u8>,
}

// SAFETY: `VkAlloc` is only accessed while holding the allocator `Mutex`.
unsafe impl Send for VkAlloc {}

pub struct VkContext {
    pub fns: VkFnTable,
    pub instance: VkInstance,
    pub device: VkDevice,
    pub queue: VkQueue,
    pub queue_family_index: u32,
    pub mem_props: VkPhysicalDeviceMemoryProperties,
    pub device_name: String,
    pub is_software: bool,
    pub subgroup_size: usize,
    pub total_vram_bytes: usize,
}

// SAFETY: Vulkan handles (`VkInstance`, `VkDevice`, `VkQueue`) are thread-safe when queue submissions
// are externally synchronized (enforced via `Mutex` in `VkComputeEngine`).
unsafe impl Send for VkContext {}
// SAFETY: Same external synchronization invariant via `Mutex`.
unsafe impl Sync for VkContext {}

impl VkContext {
    pub fn new(allow_software: bool) -> Result<Self> {
        let fns = VkFnTable::load()?;
        let app_name = CString::new("nulkast-llm").unwrap();
        let engine_name = CString::new("nk-backend-vulkan").unwrap();
        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: vk_make_api_version(0, 0, 1, 0),
            pEngineName: engine_name.as_ptr(),
            engineVersion: vk_make_api_version(0, 0, 1, 0),
            apiVersion: vk_make_api_version(0, 1, 2, 0),
        };
        let inst_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        // SAFETY: `inst_info` and `instance` are valid stack pointers matching Vulkan 1.2 ABI.
        vk_check(unsafe { (fns.vkCreateInstance)(&inst_info, ptr::null(), &mut instance) }, "vkCreateInstance")?;

        let mut dev_count: u32 = 0;
        // SAFETY: `instance` was created above.
        vk_check(
            unsafe { (fns.vkEnumeratePhysicalDevices)(instance, &mut dev_count, ptr::null_mut()) },
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if dev_count == 0 {
            // SAFETY: Cleaning up valid `instance` before returning error.
            unsafe { (fns.vkDestroyInstance)(instance, ptr::null()) };
            return Err(NkError::Backend("No Vulkan physical devices found".into()));
        }
        let mut devs = vec![ptr::null_mut(); dev_count as usize];
        // SAFETY: `devs` has length `dev_count`.
        vk_check(
            unsafe { (fns.vkEnumeratePhysicalDevices)(instance, &mut dev_count, devs.as_mut_ptr()) },
            "vkEnumeratePhysicalDevices",
        )?;

        // Score devices: Discrete GPU (3) > Integrated GPU (2) > Virtual GPU (1) > CPU/llvmpipe (0).
        let mut best: Option<(i32, VkPhysicalDevice, String, u32, u32)> = None;
        for &pd in &devs {
            let mut props: VkPhysicalDevicePropertiesHead =
                // SAFETY: POD C struct zero-initialized before Vulkan writes to it.
                unsafe { std::mem::zeroed() };
            // SAFETY: `pd` is a valid physical device handle.
            unsafe { (fns.vkGetPhysicalDeviceProperties)(pd, &mut props) };
            let name = cstr_from_bytes(&props.deviceName);
            let is_sw = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
            if is_sw && !allow_software {
                continue;
            }
            let score = match props.deviceType {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 300,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 200,
                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 100,
                VK_PHYSICAL_DEVICE_TYPE_CPU => 10,
                _ => 50,
            };
            // Find a compute queue family
            let mut qf_count: u32 = 0;
            // SAFETY: Querying queue family count on valid `pd`.
            unsafe { (fns.vkGetPhysicalDeviceQueueFamilyProperties)(pd, &mut qf_count, ptr::null_mut()) };
            let mut qfs = vec![
                VkQueueFamilyProperties {
                    queueFlags: 0,
                    queueCount: 0,
                    timestampValidBits: 0,
                    minImageTransferGranularity: VkExtent3D { width: 0, height: 0, depth: 0 },
                };
                qf_count as usize
            ];
            // SAFETY: `qfs` has length `qf_count`.
            unsafe { (fns.vkGetPhysicalDeviceQueueFamilyProperties)(pd, &mut qf_count, qfs.as_mut_ptr()) };
            let compute_qf = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queueCount > 0)
                .map(|(i, _)| i as u32);
            if let Some(qf) = compute_qf
                && best.as_ref().is_none_or(|b| score > b.0)
            {
                best = Some((score, pd, name, props.deviceType, qf));
            }
        }

        let Some((_, phys_device, device_name, device_type, queue_family_index)) = best else {
            // SAFETY: Cleaning up valid `instance`.
            unsafe { (fns.vkDestroyInstance)(instance, ptr::null()) };
            return Err(NkError::Backend(
                "No suitable Vulkan compute GPU found (set NULKAST_VULKAN_ALLOW_SW=1 or --backend vulkan to allow software llvmpipe)".into(),
            ));
        };

        let mut mem_props: VkPhysicalDeviceMemoryProperties =
            // SAFETY: POD C struct zero-initialized before Vulkan writes to it.
            unsafe { std::mem::zeroed() };
        // SAFETY: `phys_device` is valid.
        unsafe { (fns.vkGetPhysicalDeviceMemoryProperties)(phys_device, &mut mem_props) };

        let mut total_vram: usize = 0;
        for heap in mem_props.memoryHeaps.iter().take((mem_props.memoryHeapCount as usize).min(16)) {
            if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                total_vram = total_vram.max(heap.size as usize);
            }
        }
        if total_vram == 0 && mem_props.memoryHeapCount > 0 {
            total_vram = mem_props.memoryHeaps[0].size as usize;
        }

        let priority: f32 = 1.0;
        let q_info = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: queue_family_index,
            queueCount: 1,
            pQueuePriorities: &priority,
        };
        let dev_info = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &q_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        // SAFETY: `phys_device` and `dev_info` are valid.
        vk_check(
            unsafe { (fns.vkCreateDevice)(phys_device, &dev_info, ptr::null(), &mut device) },
            "vkCreateDevice",
        )?;

        let mut queue: VkQueue = ptr::null_mut();
        // SAFETY: `device` and `queue_family_index` are valid.
        unsafe { (fns.vkGetDeviceQueue)(device, queue_family_index, 0, &mut queue) };

        let mut subgroup_size: usize = 32;
        if let Some(get_props2) = fns.vkGetPhysicalDeviceProperties2 {
            let mut sg_props = VkPhysicalDeviceSubgroupProperties {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                pNext: ptr::null_mut(),
                subgroupSize: 0,
                supportedStages: 0,
                supportedOperations: 0,
                quadOperationsInAllStages: 0,
            };
            let mut props2 = VkPhysicalDeviceProperties2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: (&mut sg_props as *mut VkPhysicalDeviceSubgroupProperties) as *mut c_void,
                // SAFETY: POD C struct zero-initialized before Vulkan writes to it.
                properties: unsafe { std::mem::zeroed() },
            };
            // SAFETY: `phys_device` and `props2` (chained to `sg_props`) are valid.
            unsafe { get_props2(phys_device, &mut props2) };
            if sg_props.subgroupSize >= 4 && sg_props.subgroupSize <= 128 {
                subgroup_size = sg_props.subgroupSize as usize;
            }
        }

        let is_software = device_type == VK_PHYSICAL_DEVICE_TYPE_CPU;
        Ok(Self {
            fns,
            instance,
            device,
            queue,
            queue_family_index,
            mem_props,
            device_name,
            is_software,
            subgroup_size,
            total_vram_bytes: total_vram,
        })
    }

    pub fn find_memory_type(&self, type_bits: u32, required: VkFlags, preferred: VkFlags) -> Result<u32> {
        let count = (self.mem_props.memoryTypeCount as usize).min(32);
        // First pass: required + preferred
        for (i, mt) in self.mem_props.memoryTypes.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0
                && (mt.propertyFlags & (required | preferred)) == (required | preferred)
            {
                return Ok(i as u32);
            }
        }
        // Second pass: required only
        for (i, mt) in self.mem_props.memoryTypes.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0 && (mt.propertyFlags & required) == required {
                return Ok(i as u32);
            }
        }
        Err(NkError::Backend(format!(
            "No matching Vulkan memory type (bits=0x{type_bits:x}, req=0x{required:x})"
        )))
    }

    pub fn create_raw_buffer(
        &self,
        size: usize,
        usage: VkFlags,
        required_mem: VkFlags,
        preferred_mem: VkFlags,
        map_host: bool,
    ) -> Result<VkAlloc> {
        let alloc_size = size.max(16);
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: alloc_size as VkDeviceSize,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        // SAFETY: `self.device` and `bci` are valid.
        vk_check(
            unsafe { (self.fns.vkCreateBuffer)(self.device, &bci, ptr::null(), &mut buffer) },
            "vkCreateBuffer",
        )?;

        let mut req: VkMemoryRequirements = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `buffer` was just created on `self.device`.
        unsafe { (self.fns.vkGetBufferMemoryRequirements)(self.device, buffer, &mut req) };
        let mem_idx = self.find_memory_type(req.memoryTypeBits, required_mem, preferred_mem)?;

        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        // SAFETY: `mai` uses requirements returned by Vulkan for `buffer`.
        let rc = unsafe { (self.fns.vkAllocateMemory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleanup `buffer` on allocation failure.
            unsafe { (self.fns.vkDestroyBuffer)(self.device, buffer, ptr::null()) };
            return vk_check(rc, "vkAllocateMemory").map(|()| unreachable!());
        }
        // SAFETY: Binding newly allocated `memory` at offset 0 to `buffer`.
        vk_check(
            unsafe { (self.fns.vkBindBufferMemory)(self.device, buffer, memory, 0) },
            "vkBindBufferMemory",
        )?;

        let host_ptr = if map_host {
            let mut p: *mut c_void = ptr::null_mut();
            // SAFETY: `memory` was allocated with `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`.
            vk_check(
                unsafe { (self.fns.vkMapMemory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut p) },
                "vkMapMemory",
            )?;
            Some(p as *mut u8)
        } else {
            None
        };

        Ok(VkAlloc {
            buffer,
            memory,
            size: alloc_size,
            host_ptr,
        })
    }

    pub fn destroy_raw_buffer(&self, alloc: VkAlloc) {
        if alloc.host_ptr.is_some() {
            // SAFETY: `alloc.memory` was mapped in `create_raw_buffer`.
            unsafe { (self.fns.vkUnmapMemory)(self.device, alloc.memory) };
        }
        // SAFETY: `alloc.buffer` and `alloc.memory` belong to `self.device`.
        unsafe {
            (self.fns.vkDestroyBuffer)(self.device, alloc.buffer, ptr::null());
            (self.fns.vkFreeMemory)(self.device, alloc.memory, ptr::null());
        }
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // SAFETY: Destroying Vulkan device and instance on shutdown.
        unsafe {
            let _ = (self.fns.vkQueueWaitIdle)(self.queue);
            (self.fns.vkDestroyDevice)(self.device, ptr::null());
            (self.fns.vkDestroyInstance)(self.instance, ptr::null());
        }
    }
}

/// Virtual-address table mapping `DeviceBuf(u64)` (including arbitrary `.offset_bytes`/`.offset_f32`)
/// onto `(VkBuffer, byte_offset, size)`.
pub struct VkMemTable {
    next_addr: u64,
    allocs: BTreeMap<u64, VkAlloc>,
    allocated_bytes: usize,
    staging: Option<VkAlloc>,
    decode_staging: Option<VkAlloc>,
    next_pinned: usize,
    pinned: BTreeMap<usize, Vec<u8>>,
}

impl VkMemTable {
    pub fn new() -> Self {
        Self {
            next_addr: 0x1_0000_0000,
            allocs: BTreeMap::new(),
            allocated_bytes: 0,
            staging: None,
            decode_staging: None,
            next_pinned: 1,
            pinned: BTreeMap::new(),
        }
    }

    pub fn alloc_device(&mut self, ctx: &VkContext, bytes: usize) -> Result<DeviceBuf> {
        let size = bytes.max(16);
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        // On discrete GPUs this picks DEVICE_LOCAL; on unified/CPU devices it can also be HOST_VISIBLE!
        let alloc = ctx.create_raw_buffer(
            size,
            usage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            false,
        )?;
        let base = self.next_addr;
        let stride = ((size as u64 + 255) & !255) + 4096;
        self.next_addr = base.checked_add(stride).ok_or_else(|| {
            NkError::Backend("Vulkan virtual address space exhausted".into())
        })?;
        self.allocated_bytes = self.allocated_bytes.saturating_add(size);
        self.allocs.insert(base, alloc);
        Ok(DeviceBuf(base))
    }

    pub fn free_device(&mut self, ctx: &VkContext, buf: DeviceBuf) {
        if buf.0 == 0 {
            return;
        }
        if let Some(alloc) = self.allocs.remove(&buf.0) {
            self.allocated_bytes = self.allocated_bytes.saturating_sub(alloc.size);
            ctx.destroy_raw_buffer(alloc);
        }
    }

    pub fn resolve(&self, buf: DeviceBuf) -> Result<(VkBuffer, usize, usize)> {
        let (&base, alloc) = self
            .allocs
            .range(..=buf.0)
            .next_back()
            .ok_or_else(|| NkError::Backend(format!("Invalid Vulkan DeviceBuf(0x{:x})", buf.0)))?;
        let off = (buf.0 - base) as usize;
        if off > alloc.size {
            return Err(NkError::Backend(format!(
                "Vulkan DeviceBuf(0x{:x}) out of bounds (off={off}, size={})",
                buf.0, alloc.size
            )));
        }
        Ok((alloc.buffer, off, alloc.size - off))
    }

    pub fn ensure_staging(&mut self, ctx: &VkContext, min_bytes: usize) -> Result<&VkAlloc> {
        let need = min_bytes.max(4 * 1024 * 1024);
        let must_grow = self.staging.as_ref().is_none_or(|s| s.size < need);
        if must_grow {
            if let Some(old) = self.staging.take() {
                ctx.destroy_raw_buffer(old);
            }
            let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            let req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let alloc = ctx.create_raw_buffer(need, usage, req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)?;
            self.staging = Some(alloc);
        }
        Ok(self.staging.as_ref().unwrap())
    }

    pub fn ensure_decode_staging(&mut self, ctx: &VkContext, min_bytes: usize) -> Result<&VkAlloc> {
        let need = min_bytes.max(64 * 1024);
        let must_grow = self.decode_staging.as_ref().is_none_or(|s| s.size < need);
        if must_grow {
            if let Some(old) = self.decode_staging.take() {
                ctx.destroy_raw_buffer(old);
            }
            let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            let req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let alloc = ctx.create_raw_buffer(need, usage, req, 0, true)?;
            self.decode_staging = Some(alloc);
        }
        Ok(self.decode_staging.as_ref().unwrap())
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    pub fn alloc_pinned(&mut self, src: &[u8]) -> PinnedBuf {
        let id = self.next_pinned;
        self.next_pinned += 1;
        self.pinned.insert(id, src.to_vec());
        PinnedBuf(id)
    }

    pub fn free_pinned(&mut self, buf: PinnedBuf) {
        self.pinned.remove(&buf.0);
    }

    pub fn get_pinned(&self, buf: PinnedBuf) -> Option<&[u8]> {
        self.pinned.get(&buf.0).map(|v| v.as_slice())
    }

    pub fn destroy_all(&mut self, ctx: &VkContext) {
        if let Some(st) = self.staging.take() {
            ctx.destroy_raw_buffer(st);
        }
        if let Some(ds) = self.decode_staging.take() {
            ctx.destroy_raw_buffer(ds);
        }
        let allocs = std::mem::take(&mut self.allocs);
        for (_, a) in allocs {
            ctx.destroy_raw_buffer(a);
        }
        self.allocated_bytes = 0;
    }
}
