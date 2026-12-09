//! Vulkan compute pipeline cache, descriptor pool, and single-submit batched command recorder.
//!
//! Batches an entire forward pass (hundreds of shader dispatches) into ONE Vulkan command buffer
//! and submits once on `flush()`, eliminating per-op driver overhead.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::ptr;

use nk_core::{NkError, Result};

use crate::vk_ffi::*;
use crate::vk_mem::VkContext;

const MAX_DESCRIPTOR_SETS: u32 = 4096;
const MAX_STORAGE_DESCRIPTORS: u32 = 32768;

pub struct VkPipelineEntry {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
    pub pipeline: VkPipeline,
    pub num_bindings: u32,
}

pub struct VkComputeEngine {
    pub cmd_pool: VkCommandPool,
    pub cmd_buf: VkCommandBuffer,
    pub fence: VkFence,
    pub desc_pool: VkDescriptorPool,
    pub pipelines: HashMap<&'static str, VkPipelineEntry>,
    pub recording: bool,
    pub sets_used: u32,
    pub dummy_buf: VkBuffer,
}

// SAFETY: `VkComputeEngine` is always owned inside a `Mutex` in `VulkanBackend`.
unsafe impl Send for VkComputeEngine {}

impl VkComputeEngine {
    pub fn new(ctx: &VkContext, dummy_buf: VkBuffer) -> Result<Self> {
        let cp_info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: ctx.queue_family_index,
        };
        let mut cmd_pool: VkCommandPool = 0;
        // SAFETY: `ctx.device` and `cp_info` are valid.
        vk_check(
            unsafe { (ctx.fns.vkCreateCommandPool)(ctx.device, &cp_info, ptr::null(), &mut cmd_pool) },
            "vkCreateCommandPool",
        )?;

        let cb_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        // SAFETY: `cmd_pool` was created above.
        vk_check(
            unsafe { (ctx.fns.vkAllocateCommandBuffers)(ctx.device, &cb_info, &mut cmd_buf) },
            "vkAllocateCommandBuffers",
        )?;

        let f_info = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        // SAFETY: Creating unsignaled fence on valid `ctx.device`.
        vk_check(
            unsafe { (ctx.fns.vkCreateFence)(ctx.device, &f_info, ptr::null(), &mut fence) },
            "vkCreateFence",
        )?;

        let pool_size = VkDescriptorPoolSize {
            typ: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: MAX_STORAGE_DESCRIPTORS,
        };
        let dp_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: MAX_DESCRIPTOR_SETS,
            poolSizeCount: 1,
            pPoolSizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        // SAFETY: Creating descriptor pool on valid `ctx.device`.
        vk_check(
            unsafe { (ctx.fns.vkCreateDescriptorPool)(ctx.device, &dp_info, ptr::null(), &mut desc_pool) },
            "vkCreateDescriptorPool",
        )?;

        Ok(Self {
            cmd_pool,
            cmd_buf,
            fence,
            desc_pool,
            pipelines: HashMap::new(),
            recording: false,
            sets_used: 0,
            dummy_buf,
        })
    }

    pub fn register_pipeline(
        &mut self,
        ctx: &VkContext,
        name: &'static str,
        spv_bytes: &[u8],
        num_bindings: u32,
        push_const_bytes: u32,
    ) -> Result<()> {
        if !spv_bytes.len().is_multiple_of(4) || spv_bytes.is_empty() {
            return Err(NkError::Backend(format!("Invalid SPIR-V byte length for {name}")));
        }
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let sm_info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let mut module: VkShaderModule = 0;
        // SAFETY: `words` is 4-byte aligned valid SPIR-V bytecode.
        vk_check(
            unsafe { (ctx.fns.vkCreateShaderModule)(ctx.device, &sm_info, ptr::null(), &mut module) },
            "vkCreateShaderModule",
        )?;

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            })
            .collect();
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: num_bindings,
            pBindings: bindings.as_ptr(),
        };
        let mut set_layout: VkDescriptorSetLayout = 0;
        // SAFETY: `bindings` has `num_bindings` entries.
        vk_check(
            unsafe { (ctx.fns.vkCreateDescriptorSetLayout)(ctx.device, &dsl_info, ptr::null(), &mut set_layout) },
            "vkCreateDescriptorSetLayout",
        )?;

        let pc_range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_const_bytes,
        };
        let pl_info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &set_layout,
            pushConstantRangeCount: if push_const_bytes > 0 { 1 } else { 0 },
            pPushConstantRanges: if push_const_bytes > 0 { &pc_range } else { ptr::null() },
        };
        let mut pipe_layout: VkPipelineLayout = 0;
        // SAFETY: `set_layout` and optional `pc_range` are valid.
        vk_check(
            unsafe { (ctx.fns.vkCreatePipelineLayout)(ctx.device, &pl_info, ptr::null(), &mut pipe_layout) },
            "vkCreatePipelineLayout",
        )?;

        let entry_name = CString::new("main").unwrap();
        let cp_info = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module,
                pName: entry_name.as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
            layout: pipe_layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipeline: VkPipeline = 0;
        // SAFETY: Creating compute pipeline from validated `module` and `pipe_layout`.
        let rc = unsafe {
            (ctx.fns.vkCreateComputePipelines)(ctx.device, 0, 1, &cp_info, ptr::null(), &mut pipeline)
        };
        // SAFETY: Shader module can be destroyed immediately after pipeline creation.
        unsafe { (ctx.fns.vkDestroyShaderModule)(ctx.device, module, ptr::null()) };
        vk_check(rc, name)?;

        self.pipelines.insert(
            name,
            VkPipelineEntry {
                set_layout,
                pipe_layout,
                pipeline,
                num_bindings,
            },
        );
        Ok(())
    }

    pub fn ensure_recording(&mut self, ctx: &VkContext) -> Result<()> {
        if self.recording {
            return Ok(());
        }
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `self.cmd_buf` is in initial/reset state.
        vk_check(unsafe { (ctx.fns.vkBeginCommandBuffer)(self.cmd_buf, &bi) }, "vkBeginCommandBuffer")?;
        self.recording = true;
        Ok(())
    }

    pub fn barrier(&mut self, ctx: &VkContext, src_stage: VkFlags, dst_stage: VkFlags) -> Result<()> {
        self.ensure_recording(ctx)?;
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        // SAFETY: `self.cmd_buf` is actively recording.
        unsafe {
            (ctx.fns.vkCmdPipelineBarrier)(
                self.cmd_buf,
                src_stage,
                dst_stage,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    pub fn cmd_copy_buffer(
        &mut self,
        ctx: &VkContext,
        src: VkBuffer,
        src_off: usize,
        dst: VkBuffer,
        dst_off: usize,
        size: usize,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        self.ensure_recording(ctx)?;
        let region = VkBufferCopy {
            srcOffset: src_off as VkDeviceSize,
            dstOffset: dst_off as VkDeviceSize,
            size: size as VkDeviceSize,
        };
        // SAFETY: `src` and `dst` are valid Vulkan buffers with bounds checked by caller.
        unsafe { (ctx.fns.vkCmdCopyBuffer)(self.cmd_buf, src, dst, 1, &region) };
        self.barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
    }

    pub fn cmd_fill_zero(&mut self, ctx: &VkContext, dst: VkBuffer, off: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.ensure_recording(ctx)?;
        let aligned_bytes = (bytes + 3) & !3;
        // SAFETY: `dst` is valid and `vkCmdFillBuffer` requires 4-byte aligned size.
        unsafe {
            (ctx.fns.vkCmdFillBuffer)(self.cmd_buf, dst, off as VkDeviceSize, aligned_bytes as VkDeviceSize, 0);
        }
        self.barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch<T: Copy>(
        &mut self,
        ctx: &VkContext,
        name: &'static str,
        buffers: &[VkBuffer],
        push_consts: &T,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        self.dispatch_ex(ctx, name, buffers, push_consts, gx, gy, gz, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ex<T: Copy>(
        &mut self,
        ctx: &VkContext,
        name: &'static str,
        buffers: &[VkBuffer],
        push_consts: &T,
        gx: u32,
        gy: u32,
        gz: u32,
        emit_barrier: bool,
    ) -> Result<()> {
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        // Flush before running out of descriptor sets in the pool.
        if self.sets_used >= MAX_DESCRIPTOR_SETS - 8 {
            self.flush(ctx)?;
        }
        self.ensure_recording(ctx)?;

        let (set_layout, pipe_layout, pipeline, num_bindings) = {
            let p = self
                .pipelines
                .get(name)
                .ok_or_else(|| NkError::Backend(format!("Vulkan pipeline '{name}' not registered")))?;
            (p.set_layout, p.pipe_layout, p.pipeline, p.num_bindings)
        };
        if buffers.len() != num_bindings as usize {
            return Err(NkError::Backend(format!(
                "Vulkan pipeline '{name}' expects {num_bindings} buffers, got {}",
                buffers.len()
            )));
        }

        let ds_alloc = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: self.desc_pool,
            descriptorSetCount: 1,
            pSetLayouts: &set_layout,
        };
        let mut dset: VkDescriptorSet = 0;
        // SAFETY: `self.desc_pool` has capacity checked above.
        vk_check(
            unsafe { (ctx.fns.vkAllocateDescriptorSets)(ctx.device, &ds_alloc, &mut dset) },
            "vkAllocateDescriptorSets",
        )?;
        self.sets_used += 1;

        let buf_infos: Vec<VkDescriptorBufferInfo> = buffers
            .iter()
            .map(|&b| VkDescriptorBufferInfo {
                buffer: if b == 0 { self.dummy_buf } else { b },
                offset: 0,
                range: VK_WHOLE_SIZE,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: dset,
                dstBinding: i as u32,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: bi,
                pTexelBufferView: ptr::null(),
            })
            .collect();
        // SAFETY: `writes` references `buf_infos` alive for the duration of `vkUpdateDescriptorSets`.
        unsafe {
            (ctx.fns.vkUpdateDescriptorSets)(ctx.device, writes.len() as u32, writes.as_ptr(), 0, ptr::null());
            (ctx.fns.vkCmdBindPipeline)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (ctx.fns.vkCmdBindDescriptorSets)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &dset,
                0,
                ptr::null(),
            );
            let pc_size = std::mem::size_of::<T>() as u32;
            if pc_size > 0 {
                (ctx.fns.vkCmdPushConstants)(
                    self.cmd_buf,
                    pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    pc_size,
                    (push_consts as *const T) as *const c_void,
                );
            }
            (ctx.fns.vkCmdDispatch)(self.cmd_buf, gx, gy, gz);
        }
        if emit_barrier {
            self.barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
        } else {
            Ok(())
        }
    }

    pub fn flush(&mut self, ctx: &VkContext) -> Result<()> {
        if !self.recording {
            return Ok(());
        }
        // SAFETY: Ending actively recording `self.cmd_buf`, submitting, and waiting on `self.fence`.
        vk_check(unsafe { (ctx.fns.vkEndCommandBuffer)(self.cmd_buf) }, "vkEndCommandBuffer")?;
        self.recording = false;

        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &self.cmd_buf,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `ctx.queue`, `submit`, and `self.fence` are valid.
        vk_check(unsafe { (ctx.fns.vkQueueSubmit)(ctx.queue, 1, &submit, self.fence) }, "vkQueueSubmit")?;
        // SAFETY: Waiting indefinitely for submitted work to finish before resetting pool/cmdbuf.
        vk_check(
            unsafe { (ctx.fns.vkWaitForFences)(ctx.device, 1, &self.fence, VK_TRUE, u64::MAX) },
            "vkWaitForFences",
        )?;
        // SAFETY: Fence is signaled, safe to reset fence, command buffer, and descriptor pool.
        vk_check(unsafe { (ctx.fns.vkResetFences)(ctx.device, 1, &self.fence) }, "vkResetFences")?;
        vk_check(unsafe { (ctx.fns.vkResetCommandBuffer)(self.cmd_buf, 0) }, "vkResetCommandBuffer")?;
        vk_check(unsafe { (ctx.fns.vkResetDescriptorPool)(ctx.device, self.desc_pool, 0) }, "vkResetDescriptorPool")?;
        self.sets_used = 0;
        Ok(())
    }

    pub fn destroy_all(&mut self, ctx: &VkContext) {
        let _ = self.flush(ctx);
        for (_, p) in self.pipelines.drain() {
            // SAFETY: Destroying pipelines owned by `ctx.device`.
            unsafe {
                (ctx.fns.vkDestroyPipeline)(ctx.device, p.pipeline, ptr::null());
                (ctx.fns.vkDestroyPipelineLayout)(ctx.device, p.pipe_layout, ptr::null());
                (ctx.fns.vkDestroyDescriptorSetLayout)(ctx.device, p.set_layout, ptr::null());
            }
        }
        // SAFETY: Destroying pool, fence, and command pool owned by `ctx.device`.
        unsafe {
            (ctx.fns.vkDestroyDescriptorPool)(ctx.device, self.desc_pool, ptr::null());
            (ctx.fns.vkDestroyFence)(ctx.device, self.fence, ptr::null());
            (ctx.fns.vkDestroyCommandPool)(ctx.device, self.cmd_pool, ptr::null());
        }
    }
}
