//! Zero-bloat Vulkan 1.2/1.3 C ABI & runtime `libvulkan.so.1` dynamic loader.
//!
//! Mirrors `nk-backend-cuda`'s zero-link-dependency design: a single `nk` binary runs on
//! CUDA, Vulkan (AMD/Intel/NVIDIA/Lavapipe), and CPU-only systems without link-time SDK bloat.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use nk_core::{NkError, Result};

// ---------------------------------------------------------------------------
// Fundamental Vulkan types
// ---------------------------------------------------------------------------

pub type VkResult = i32;
pub type VkFlags = u32;
pub type VkBool32 = u32;
pub type VkDeviceSize = u64;

pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandPool = u64;
pub type VkCommandBuffer = *mut c_void;
pub type VkFence = u64;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkShaderModule = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkPipelineLayout = u64;
pub type VkPipeline = u64;
pub type VkPipelineCache = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

// Structure types
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;

// Queue flags
pub const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
pub const VK_QUEUE_TRANSFER_BIT: VkFlags = 0x0000_0004;

// Buffer usage flags
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;

// Sharing mode
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

// Memory property flags
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;

// Memory heap flags
pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;

// Shader stage / pipeline / descriptor constants
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
pub const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 0x0000_0001;

// Pipeline stage & access flags for compute barriers
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;

// Physical device types
pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

// ---------------------------------------------------------------------------
// Vulkan C Structs (exact C ABI layout for x86_64 / aarch64 Linux)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct VkApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pApplicationInfo: *const VkApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkQueueFamilyProperties {
    pub queueFlags: VkFlags,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryType {
    pub propertyFlags: VkFlags,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [VkMemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub struct VkPhysicalDevicePropertiesHead {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [u8; 256],
    pub pipelineCacheUUID: [u8; 16],
    pub _rest: [u8; 768],
}

#[repr(C)]
pub struct VkPhysicalDeviceSubgroupProperties {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub subgroupSize: u32,
    pub supportedStages: VkFlags,
    pub supportedOperations: VkFlags,
    pub quadOperationsInAllStages: VkBool32,
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub properties: VkPhysicalDevicePropertiesHead,
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memoryTypeBits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: VkDeviceSize,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: VkCommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const u64,
    pub pWaitDstStageMask: *const VkFlags,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const VkCommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const u64,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkBufferCopy {
    pub srcOffset: VkDeviceSize,
    pub dstOffset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: VkFlags,
    pub pImmutableSamplers: *const u64,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub bindingCount: u32,
    pub pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub stageFlags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub typ: u32,
    pub descriptorCount: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub descriptorPool: VkDescriptorPool,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dstSet: VkDescriptorSet,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const c_void,
    pub pBufferInfo: *const VkDescriptorBufferInfo,
    pub pTexelBufferView: *const u64,
}

// ---------------------------------------------------------------------------
// Dynamic loader (`dlopen("libvulkan.so.1")`)
// ---------------------------------------------------------------------------

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
const RTLD_NOW: i32 = 2;

pub struct VkFnTable {
    _lib: *mut c_void,
    pub vkCreateInstance:
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult,
    pub vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
    pub vkEnumeratePhysicalDevices:
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    pub vkGetPhysicalDeviceProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDevicePropertiesHead),
    pub vkGetPhysicalDeviceProperties2:
        Option<unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2)>,
    pub vkGetPhysicalDeviceMemoryProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    pub vkGetPhysicalDeviceQueueFamilyProperties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    pub vkCreateDevice: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    pub vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
    pub vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    pub vkCreateBuffer: unsafe extern "C" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    pub vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    pub vkGetBufferMemoryRequirements:
        unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    pub vkAllocateMemory: unsafe extern "C" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    pub vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub vkBindBufferMemory:
        unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    pub vkMapMemory: unsafe extern "C" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    pub vkUnmapMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    pub vkCreateCommandPool: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    pub vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    pub vkAllocateCommandBuffers: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    pub vkResetCommandBuffer: unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult,
    pub vkBeginCommandBuffer:
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    pub vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    pub vkQueueSubmit:
        unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    pub vkQueueWaitIdle: unsafe extern "C" fn(VkQueue) -> VkResult,
    pub vkCreateFence: unsafe extern "C" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult,
    pub vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    pub vkWaitForFences:
        unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    pub vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
    pub vkCmdCopyBuffer:
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    pub vkCmdFillBuffer:
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32),
    pub vkCmdPipelineBarrier: unsafe extern "C" fn(
        VkCommandBuffer,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    pub vkCreateShaderModule: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    pub vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    pub vkCreateDescriptorSetLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    pub vkDestroyDescriptorSetLayout:
        unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    pub vkCreatePipelineLayout: unsafe extern "C" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    pub vkDestroyPipelineLayout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    pub vkCreateComputePipelines: unsafe extern "C" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    pub vkCreateDescriptorPool: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    pub vkDestroyDescriptorPool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    pub vkResetDescriptorPool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult,
    pub vkAllocateDescriptorSets: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    pub vkUpdateDescriptorSets:
        unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    pub vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    pub vkCmdBindDescriptorSets: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    pub vkCmdPushConstants:
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
    pub vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
}

// SAFETY: Vulkan function pointers loaded from `libvulkan.so.1` are immutable and thread-safe.
unsafe impl Send for VkFnTable {}
// SAFETY: Vulkan function pointers loaded from `libvulkan.so.1` are immutable and thread-safe.
unsafe impl Sync for VkFnTable {}

#[cfg(unix)]
unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).map_err(|_| NkError::Backend("invalid symbol name".into()))?;
    // SAFETY: `lib` is a valid dlopen handle and `cname` is a NUL-terminated C string.
    let ptr = unsafe { dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(NkError::Backend(format!("libvulkan symbol missing: {name}")));
    }
    // SAFETY: Caller guarantees `T` matches the exact C function pointer signature of `name`.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

impl VkFnTable {
    #[cfg(unix)]
    pub fn load() -> Result<Self> {
        let candidates = ["libvulkan.so.1", "libvulkan.so"];
        let mut lib: *mut c_void = ptr::null_mut();
        for name in candidates {
            let cname = CString::new(name).unwrap();
            // SAFETY: `cname` is a valid NUL-terminated library name.
            lib = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err(NkError::Backend(
                "libvulkan.so.1 not found (install Vulkan loader / mesa-vulkan-drivers)".into(),
            ));
        }

        // SAFETY: Every symbol name matches its exact Vulkan 1.0–1.3 C API function pointer type.
        unsafe {
            Ok(Self {
                _lib: lib,
                vkCreateInstance: load_sym(lib, "vkCreateInstance")?,
                vkDestroyInstance: load_sym(lib, "vkDestroyInstance")?,
                vkEnumeratePhysicalDevices: load_sym(lib, "vkEnumeratePhysicalDevices")?,
                vkGetPhysicalDeviceProperties: load_sym(lib, "vkGetPhysicalDeviceProperties")?,
                vkGetPhysicalDeviceProperties2: load_sym(lib, "vkGetPhysicalDeviceProperties2").ok(),
                vkGetPhysicalDeviceMemoryProperties: load_sym(
                    lib,
                    "vkGetPhysicalDeviceMemoryProperties",
                )?,
                vkGetPhysicalDeviceQueueFamilyProperties: load_sym(
                    lib,
                    "vkGetPhysicalDeviceQueueFamilyProperties",
                )?,
                vkCreateDevice: load_sym(lib, "vkCreateDevice")?,
                vkDestroyDevice: load_sym(lib, "vkDestroyDevice")?,
                vkGetDeviceQueue: load_sym(lib, "vkGetDeviceQueue")?,
                vkCreateBuffer: load_sym(lib, "vkCreateBuffer")?,
                vkDestroyBuffer: load_sym(lib, "vkDestroyBuffer")?,
                vkGetBufferMemoryRequirements: load_sym(lib, "vkGetBufferMemoryRequirements")?,
                vkAllocateMemory: load_sym(lib, "vkAllocateMemory")?,
                vkFreeMemory: load_sym(lib, "vkFreeMemory")?,
                vkBindBufferMemory: load_sym(lib, "vkBindBufferMemory")?,
                vkMapMemory: load_sym(lib, "vkMapMemory")?,
                vkUnmapMemory: load_sym(lib, "vkUnmapMemory")?,
                vkCreateCommandPool: load_sym(lib, "vkCreateCommandPool")?,
                vkDestroyCommandPool: load_sym(lib, "vkDestroyCommandPool")?,
                vkAllocateCommandBuffers: load_sym(lib, "vkAllocateCommandBuffers")?,
                vkResetCommandBuffer: load_sym(lib, "vkResetCommandBuffer")?,
                vkBeginCommandBuffer: load_sym(lib, "vkBeginCommandBuffer")?,
                vkEndCommandBuffer: load_sym(lib, "vkEndCommandBuffer")?,
                vkQueueSubmit: load_sym(lib, "vkQueueSubmit")?,
                vkQueueWaitIdle: load_sym(lib, "vkQueueWaitIdle")?,
                vkCreateFence: load_sym(lib, "vkCreateFence")?,
                vkDestroyFence: load_sym(lib, "vkDestroyFence")?,
                vkWaitForFences: load_sym(lib, "vkWaitForFences")?,
                vkResetFences: load_sym(lib, "vkResetFences")?,
                vkCmdCopyBuffer: load_sym(lib, "vkCmdCopyBuffer")?,
                vkCmdFillBuffer: load_sym(lib, "vkCmdFillBuffer")?,
                vkCmdPipelineBarrier: load_sym(lib, "vkCmdPipelineBarrier")?,
                vkCreateShaderModule: load_sym(lib, "vkCreateShaderModule")?,
                vkDestroyShaderModule: load_sym(lib, "vkDestroyShaderModule")?,
                vkCreateDescriptorSetLayout: load_sym(lib, "vkCreateDescriptorSetLayout")?,
                vkDestroyDescriptorSetLayout: load_sym(lib, "vkDestroyDescriptorSetLayout")?,
                vkCreatePipelineLayout: load_sym(lib, "vkCreatePipelineLayout")?,
                vkDestroyPipelineLayout: load_sym(lib, "vkDestroyPipelineLayout")?,
                vkCreateComputePipelines: load_sym(lib, "vkCreateComputePipelines")?,
                vkDestroyPipeline: load_sym(lib, "vkDestroyPipeline")?,
                vkCreateDescriptorPool: load_sym(lib, "vkCreateDescriptorPool")?,
                vkDestroyDescriptorPool: load_sym(lib, "vkDestroyDescriptorPool")?,
                vkResetDescriptorPool: load_sym(lib, "vkResetDescriptorPool")?,
                vkAllocateDescriptorSets: load_sym(lib, "vkAllocateDescriptorSets")?,
                vkUpdateDescriptorSets: load_sym(lib, "vkUpdateDescriptorSets")?,
                vkCmdBindPipeline: load_sym(lib, "vkCmdBindPipeline")?,
                vkCmdBindDescriptorSets: load_sym(lib, "vkCmdBindDescriptorSets")?,
                vkCmdPushConstants: load_sym(lib, "vkCmdPushConstants")?,
                vkCmdDispatch: load_sym(lib, "vkCmdDispatch")?,
            })
        }
    }

    #[cfg(not(unix))]
    pub fn load() -> Result<Self> {
        Err(NkError::Backend("Vulkan dlopen loader requires Unix".into()))
    }
}

pub fn vk_check(rc: VkResult, ctx: &str) -> Result<()> {
    if rc == VK_SUCCESS {
        Ok(())
    } else {
        Err(NkError::Backend(format!("Vulkan {ctx} failed with VkResult={rc}")))
    }
}

pub fn cstr_from_bytes(buf: &[u8]) -> String {
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    CStr::from_bytes_with_nul(&buf[..=nul.min(buf.len() - 1)])
        .ok()
        .and_then(|c| c.to_str().ok())
        .map(|s| s.to_owned())
        .unwrap_or_else(|| String::from_utf8_lossy(&buf[..nul]).into_owned())
}
