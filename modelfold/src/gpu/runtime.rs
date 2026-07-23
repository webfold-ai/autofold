//! runtime — the model-agnostic GPU dispatch layer over [`super::vulkan::Vk`].
//!
//! The device-side parallel of the CPU `Table`: a device + buffers + pipelines + a dispatch
//! abstraction, so the `simt`/`simt_nn` `_bytes` builders (the ops) run standalone, not only
//! through the decode harness. Sovereign — every call bottoms out in the dlopen'd `Vk` entry
//! points, zero crates. The generic glue is lifted from `examples/simt_decode.rs`
//! (`GpuCtx::dev`/`up`, the staging upload, the timestamp read); the model-specific graph
//! (`Node`/`Step`/`Gemv`, the layer loop) stays in that example.

use super::vulkan::*;

const STAGE_CAP: usize = 256 << 20; // 256 MiB staging window (matches simt_decode)

/// An owned device (or host-visible) buffer: the Vulkan buffer + its backing allocation. The
/// handles are leaked on drop for now (the decode path leaks too; a later pass adds `Drop`).
#[derive(Clone, Copy)]
pub struct Buffer {
    /// The Vulkan buffer handle.
    pub buffer: Handle,
    /// Its backing device allocation.
    pub memory: Handle,
}

/// A compiled compute pipeline + the layouts its descriptor sets bind against. The SPIR-V is
/// compiled ONCE here; `bind` allocates a fresh descriptor set against `dsl` per buffer set, so
/// one pipeline serves many inputs (the reusable-primitive shape).
#[derive(Clone, Copy)]
pub struct Pipeline {
    /// The compute pipeline handle.
    pub pipe: Handle,
    /// The pipeline layout (one descriptor set of storage buffers).
    pub layout: Handle,
    /// The descriptor set layout — `bindings` storage buffers.
    pub dsl: Handle,
    /// Storage buffer binding count.
    pub bindings: u32,
}

/// A descriptor set: its `bindings` storage buffers bound at (set 0, binding i).
#[derive(Clone, Copy)]
pub struct DescriptorSet {
    /// The descriptor set handle.
    pub set: Handle,
}

/// One dispatch: run `pipe` over `dset` with `groups` workgroups (x, y; z = 1).
#[derive(Clone, Copy)]
pub struct Dispatch {
    /// The pipeline to run.
    pub pipe: Pipeline,
    /// The buffers it reads/writes.
    pub dset: DescriptorSet,
    /// Workgroup counts (x, y).
    pub groups: (u32, u32),
}

/// The runtime handle — the loaded Vulkan device plus a persistent mapped staging buffer for
/// host→device uploads.
pub struct Gpu {
    /// The loaded Vulkan device — the low-level surface, for calls the runtime doesn't wrap.
    pub vk: Vk,
    stage_buf: Handle,
    stage_ptr: *mut u8,
}

impl Gpu {
    /// Load the Vulkan device and allocate the staging buffer. `Err(msg)` = honest skip (no
    /// loader / no compute device / no host-visible memory), never a hard failure — the same
    /// contract as [`Vk::load`].
    pub fn new() -> Result<Gpu, String> {
        let vk = unsafe { Vk::load()? };
        let (stage_buf, stage_mem) = unsafe {
            vk.buffer(STAGE_CAP as u64, BUFFER_USAGE_TRANSFER_SRC, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT)
        }
        .ok_or_else(|| "no host-visible memory for the staging buffer".to_string())?;
        let stage_ptr = unsafe { vk.map(stage_mem) }.cast::<u8>();
        Ok(Gpu { vk, stage_buf, stage_ptr })
    }

    /// The device name (e.g. "NVIDIA GeForce RTX 5080").
    pub fn device_name(&self) -> &str {
        &self.vk.device_name
    }

    /// A device-local storage buffer of `bytes` (min 4). Uninitialized — fill via a dispatch or
    /// `upload`. `TRANSFER_DST` so a staging copy can target it.
    pub fn device_buffer(&self, bytes: usize) -> Buffer {
        let (buffer, memory) = unsafe {
            self.vk.buffer(
                bytes.max(4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                MEMORY_DEVICE_LOCAL,
            )
        }
        .expect("device-local storage buffer");
        Buffer { buffer, memory }
    }

    /// A host-visible, coherent storage buffer of `bytes`, mapped for CPU read/write. Returns the
    /// buffer and its mapped pointer — the readback path (copy a result out, or a small param
    /// buffer the CPU writes each step).
    pub fn host_buffer(&self, bytes: usize) -> (Buffer, *mut u8) {
        let (buffer, memory) = unsafe {
            self.vk.buffer(bytes.max(4) as u64, BUFFER_USAGE_STORAGE, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT)
        }
        .expect("host-visible storage buffer");
        let ptr = unsafe { self.vk.map(memory) }.cast::<u8>();
        (Buffer { buffer, memory }, ptr)
    }

    /// Upload `data` into a fresh device-local buffer via the staging copy (chunked at the
    /// staging window). The `simt_decode` `GpuCtx::up` path, generic over element type.
    pub fn upload<T: Copy>(&self, data: &[T]) -> Buffer {
        let bytes = std::mem::size_of_val(data);
        let buf = self.device_buffer(bytes);
        unsafe { self.write(buf, data.as_ptr().cast::<u8>(), bytes) };
        buf
    }

    /// Overwrite `buf`'s first `bytes` from host memory at `src` (staging copy, chunked).
    unsafe fn write(&self, buf: Buffer, src: *const u8, bytes: usize) {
        let mut done = 0usize;
        while done < bytes {
            let n = (bytes - done).min(STAGE_CAP);
            std::ptr::copy_nonoverlapping(src.add(done), self.stage_ptr, n);
            let cb = self.vk.command_buffer();
            self.vk.begin(cb);
            let region = BufferCopy { src_offset: 0, dst_offset: done as u64, size: n as u64 };
            (self.vk.copy_buffer)(cb, self.stage_buf, buf.buffer, 1, &region);
            self.vk.barrier(cb, STAGE_TRANSFER, STAGE_COMPUTE, ACCESS_TRANSFER_WRITE, ACCESS_SHADER_READ);
            check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
            self.vk.submit_wait(cb);
            done += n;
        }
    }

    /// Compile a compute pipeline from SPIR-V `spv` with `n_bindings` storage buffers at set 0.
    /// The pipeline and its layouts are created once; `bind` reuses them per buffer set.
    pub fn pipeline(&self, spv: &[u8], n_bindings: u32) -> Pipeline {
        unsafe {
            let dsl = self.dsl(n_bindings);
            let layout = self.pipeline_layout(dsl);
            let pipe = self.vk.pipeline(spv, layout);
            Pipeline { pipe, layout, dsl, bindings: n_bindings }
        }
    }

    /// Allocate a descriptor set binding `buffers` (one per binding, in order) against `pipe`.
    pub fn bind(&self, pipe: &Pipeline, buffers: &[&Buffer]) -> DescriptorSet {
        assert_eq!(buffers.len() as u32, pipe.bindings, "bind count must match pipeline bindings");
        let handles: Vec<Handle> = buffers.iter().map(|b| b.buffer).collect();
        DescriptorSet { set: unsafe { self.descriptor_set(pipe.dsl, &handles) } }
    }

    /// Record `dispatches` into one command buffer (a memory barrier between each, so a write is
    /// visible to the next dispatch's read), submit, and wait. The whole graph, one submit.
    pub fn run(&self, dispatches: &[Dispatch]) {
        unsafe {
            let cb = self.vk.command_buffer();
            self.vk.begin(cb);
            self.record(cb, dispatches);
            check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
            self.vk.submit_wait(cb);
        }
    }

    /// Like `run`, but returns the GPU-active time in microseconds (device timestamps around the
    /// whole recorded graph). `f64::NAN` if the device reports no timestamp support.
    pub fn time(&self, dispatches: &[Dispatch]) -> f64 {
        if self.vk.timestamp_valid_bits == 0 {
            return f64::NAN;
        }
        unsafe {
            let pool = self.vk.timestamp_pool(2);
            self.vk.reset_timestamps_host(&pool);
            let cb = self.vk.command_buffer();
            self.vk.begin(cb);
            self.vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 0);
            self.record(cb, dispatches);
            self.vk.cmd_write_timestamp(cb, &pool, STAGE_ALL_COMMANDS, 1);
            check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
            self.vk.submit_wait(cb);
            let ts = self.vk.read_timestamps(&pool);
            ts[1].wrapping_sub(ts[0]) as f64 * self.vk.timestamp_period as f64 / 1000.0
        }
    }

    unsafe fn record(&self, cb: CommandBuffer, dispatches: &[Dispatch]) {
        for (i, d) in dispatches.iter().enumerate() {
            (self.vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, d.pipe.pipe);
            (self.vk.bind_sets)(cb, PIPELINE_BIND_POINT_COMPUTE, d.pipe.layout, 0, 1, &d.dset.set, 0, std::ptr::null());
            (self.vk.dispatch)(cb, d.groups.0, d.groups.1, 1);
            if i + 1 < dispatches.len() {
                self.vk.barrier(cb, STAGE_COMPUTE, STAGE_COMPUTE, ACCESS_SHADER_WRITE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
            }
        }
    }

    // ── descriptor plumbing: the buffer-independent parts of `Vk::ssbo_set`, split so one
    //    pipeline (built from the binding count) serves many descriptor sets ──

    /// A descriptor set layout of `n` compute storage buffers at (set 0, binding 0..n).
    unsafe fn dsl(&self, n: u32) -> Handle {
        let bindings: Vec<DescriptorSetLayoutBinding> = (0..n)
            .map(|i| DescriptorSetLayoutBinding {
                binding: i,
                descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: SHADER_STAGE_COMPUTE,
                p_immutable_samplers: std::ptr::null(),
            })
            .collect();
        let dslci = DescriptorSetLayoutCreateInfo {
            s_type: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            binding_count: n,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl: Handle = 0;
        check((self.vk.create_dsl)(self.vk.device, &dslci, std::ptr::null(), &mut dsl), "vkCreateDescriptorSetLayout");
        dsl
    }

    /// A pipeline layout over a single descriptor set layout, no push constants.
    unsafe fn pipeline_layout(&self, dsl: Handle) -> Handle {
        let plci = PipelineLayoutCreateInfo {
            s_type: ST_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: std::ptr::null(),
        };
        let mut layout: Handle = 0;
        check((self.vk.create_pl)(self.vk.device, &plci, std::ptr::null(), &mut layout), "vkCreatePipelineLayout");
        layout
    }

    /// A descriptor set (fresh pool) with `buffers` written at bindings 0..n.
    unsafe fn descriptor_set(&self, dsl: Handle, buffers: &[Handle]) -> Handle {
        let n = buffers.len() as u32;
        let dps = DescriptorPoolSize { ty: DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: n };
        let dpci = DescriptorPoolCreateInfo {
            s_type: ST_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &dps,
        };
        let mut dpool: Handle = 0;
        check((self.vk.create_dpool)(self.vk.device, &dpci, std::ptr::null(), &mut dpool), "vkCreateDescriptorPool");
        let dsai = DescriptorSetAllocateInfo {
            s_type: ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            descriptor_pool: dpool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
        };
        let mut dset: Handle = 0;
        check((self.vk.alloc_dsets)(self.vk.device, &dsai, &mut dset), "vkAllocateDescriptorSets");
        let infos: Vec<DescriptorBufferInfo> =
            buffers.iter().map(|&b| DescriptorBufferInfo { buffer: b, offset: 0, range: WHOLE_SIZE }).collect();
        let writes: Vec<WriteDescriptorSet> = (0..n)
            .map(|i| WriteDescriptorSet {
                s_type: ST_WRITE_DESCRIPTOR_SET,
                p_next: std::ptr::null(),
                dst_set: dset,
                dst_binding: i,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: std::ptr::null(),
                p_buffer_info: &infos[i as usize],
                p_texel_buffer_view: std::ptr::null(),
            })
            .collect();
        (self.vk.update_dsets)(self.vk.device, n, writes.as_ptr(), 0, std::ptr::null());
        dset
    }
}
