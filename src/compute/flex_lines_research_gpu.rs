//! wgpu batch candidate for CSS Flexbox §9.3 flex line collection on prepared
//! item hypothetical outer main sizes. Supported containers are flattened into
//! item and container buffers and solved either one invocation per container
//! or one workgroup per container.

use crate::compute::flex_lines_research::{FlexLinesContainerInput, FlexLinesOutput, gpu_fields, research_supported};
use crate::compute::research_gpu::{GpuLab, bind_group_entry, f32s_to_bytes, storage_entry};
use std::vec::Vec;

const WORKGROUP_SIZE: u32 = 64;
const MAX_WORKGROUP_ITEMS: usize = 256;
const PARALLEL_MIN_ITEMS: usize = usize::MAX;

const SERIAL_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> containers: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

fn solve_container(container_index: u32) {
    let base = container_index * 8u;
    let start = u32(containers[base]);
    let count = u32(containers[base + 1u]);
    let mode = u32(containers[base + 2u]);
    let limit = containers[base + 3u];
    let gap = containers[base + 4u];

    if (mode == 0u) {
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            output[start + i] = select(0.0, 1.0, i + 1u == count);
        }
        return;
    }
    if (mode == 1u) {
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            output[start + i] = 1.0;
        }
        return;
    }

    var line_start = 0u;
    loop {
        if (line_start >= count) {
            break;
        }
        var line_length = 0.0;
        var line_end = count;
        var index_in_line = 0u;
        var i = line_start;
        loop {
            if (i >= count) {
                break;
            }
            let gap_contribution = select(gap, 0.0, index_in_line == 0u);
            line_length = line_length + (items[start + i] + gap_contribution);
            if (line_length > limit && index_in_line != 0u) {
                line_end = i;
                break;
            }
            index_in_line = index_in_line + 1u;
            i = i + 1u;
        }
        for (var j: u32 = line_start; j < line_end; j = j + 1u) {
            output[start + j] = select(0.0, 1.0, j + 1u == line_end);
        }
        line_start = line_end;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let container_index = global_id.x + u32(params[1]);
    if (container_index >= u32(params[0])) {
        return;
    }
    solve_container(container_index);
}
"#;

const WORKGROUP_SHADER: &str = r#"
const WORKGROUP_LANES: u32 = 64u;
const MAX_ITEMS: u32 = 256u;
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> containers: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

var<workgroup> shared_sizes: array<f32, 256>;
var<workgroup> shared_ends: array<f32, 256>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let container_index = workgroup_id.x;
    if (container_index >= u32(params[1])) {
        return;
    }
    let lane = local_id.x;
    let base = container_index * 8u;
    let start = u32(containers[base]);
    let count = u32(containers[base + 1u]);
    let mode = u32(containers[base + 2u]);
    let limit = containers[base + 3u];
    let gap = containers[base + 4u];

    // Parallel load of the container's item sizes into workgroup memory.
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        shared_sizes[i] = items[start + i];
    }
    workgroupBarrier();

    if (lane == 0u) {
        if (mode == 0u) {
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                shared_ends[i] = select(0.0, 1.0, i + 1u == count);
            }
        } else if (mode == 1u) {
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                shared_ends[i] = 1.0;
            }
        } else {
            var line_start = 0u;
            loop {
                if (line_start >= count) {
                    break;
                }
                var line_length = 0.0;
                var line_end = count;
                var index_in_line = 0u;
                var i = line_start;
                loop {
                    if (i >= count) {
                        break;
                    }
                    let gap_contribution = select(gap, 0.0, index_in_line == 0u);
                    line_length = line_length + (shared_sizes[i] + gap_contribution);
                    if (line_length > limit && index_in_line != 0u) {
                        line_end = i;
                        break;
                    }
                    index_in_line = index_in_line + 1u;
                    i = i + 1u;
                }
                for (var j: u32 = line_start; j < line_end; j = j + 1u) {
                    shared_ends[j] = select(0.0, 1.0, j + 1u == line_end);
                }
                line_start = line_end;
            }
        }
    }
    workgroupBarrier();

    // Parallel publish of the line-end markers to global memory.
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        output[start + i] = shared_ends[i];
    }
}
"#;

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFlexLinesKernel {
    /// Use serial-per-container; the workgroup-per-container kernel measured
    /// slower at every tested container size.
    Auto,
    /// One invocation per container.
    SerialPerContainer,
    /// One workgroup per container, parallelising item load/output around the
    /// lane-0 greedy scan for containers of at most 256 items.
    WorkgroupPerContainer,
}

/// A wgpu device and pipelines that collect flex lines for batches of
/// supported containers.
pub struct GpuFlexLinesSolver {
    lab: GpuLab,
    pipeline: wgpu::ComputePipeline,
    parallel_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) struct FlexLinesPipelines {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) parallel_pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) fn create_flex_lines_pipelines(device: &wgpu::Device) -> FlexLinesPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flex_lines_research_gpu_bind_group_layout"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true)],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flex_lines_research_gpu_pipeline_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = create_pipeline(device, &pipeline_layout, "flex_lines_research_gpu_serial", SERIAL_SHADER);
    let parallel_pipeline =
        create_pipeline(device, &pipeline_layout, "flex_lines_research_gpu_workgroup", WORKGROUP_SHADER);
    FlexLinesPipelines { pipeline, parallel_pipeline, bind_group_layout }
}

impl GpuFlexLinesSolver {
    /// Create a headless wgpu device and the flex line-collection pipelines.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new("flex_lines_research_gpu")?;
        let FlexLinesPipelines { pipeline, parallel_pipeline, bind_group_layout } =
            create_flex_lines_pipelines(&lab.device);
        Ok(Self { lab, pipeline, parallel_pipeline, bind_group_layout })
    }

    /// Solve every supported container; unsupported containers return `None`.
    pub fn solve_batch(&self, inputs: &[FlexLinesContainerInput]) -> Vec<Option<FlexLinesOutput>> {
        self.solve_batch_impl(inputs, false, GpuFlexLinesKernel::Auto).0
    }

    /// Solve every supported container and report the GPU compute-pass time in nanoseconds.
    pub fn solve_batch_timed(&self, inputs: &[FlexLinesContainerInput]) -> (Vec<Option<FlexLinesOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuFlexLinesKernel::Auto)
    }

    /// Solve every supported container with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[FlexLinesContainerInput],
        kernel: GpuFlexLinesKernel,
    ) -> (Vec<Option<FlexLinesOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    fn solve_batch_impl(
        &self,
        inputs: &[FlexLinesContainerInput],
        measure_timestamps: bool,
        kernel: GpuFlexLinesKernel,
    ) -> (Vec<Option<FlexLinesOutput>>, Option<f64>) {
        let mut results: Vec<Option<FlexLinesOutput>> = vec![None; inputs.len()];
        let mut supported_indices = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            if research_supported(input) {
                supported_indices.push(index);
            }
        }
        if supported_indices.is_empty() {
            return (results, None);
        }
        let measure_timestamps = measure_timestamps && self.lab.has_timestamps();

        let mut workgroup_indices = Vec::new();
        let mut serial_indices = Vec::new();
        for &index in &supported_indices {
            let item_count = inputs[index].item_hypothetical_outer_main.len();
            let can_workgroup = item_count <= MAX_WORKGROUP_ITEMS;
            let use_workgroup = match kernel {
                GpuFlexLinesKernel::Auto => {
                    can_workgroup && item_count >= PARALLEL_MIN_ITEMS && item_count <= MAX_WORKGROUP_ITEMS
                }
                GpuFlexLinesKernel::SerialPerContainer => false,
                GpuFlexLinesKernel::WorkgroupPerContainer => can_workgroup,
            };
            if use_workgroup {
                workgroup_indices.push(index);
            } else {
                serial_indices.push(index);
            }
        }
        let workgroup_count = workgroup_indices.len();
        let serial_count = serial_indices.len();
        supported_indices = workgroup_indices.into_iter().chain(serial_indices).collect();

        let mut item_data: Vec<f32> = Vec::new();
        let mut container_data: Vec<f32> = Vec::with_capacity(supported_indices.len() * 8);
        let mut container_item_starts: Vec<(usize, usize)> = Vec::with_capacity(supported_indices.len());
        let mut total_items = 0usize;
        for &index in &supported_indices {
            let container = &inputs[index];
            let fields = gpu_fields(container).expect("supported container has line-break fields");
            let start = total_items;
            item_data.extend_from_slice(&container.item_hypothetical_outer_main);
            total_items += container.item_hypothetical_outer_main.len();
            container_data.push(start as f32);
            container_data.push(container.item_hypothetical_outer_main.len() as f32);
            container_data.push(fields.mode_code);
            container_data.push(fields.limit);
            container_data.push(fields.gap);
            container_data.push(0.0);
            container_data.push(0.0);
            container_data.push(0.0);
            container_item_starts.push((start, container.item_hypothetical_outer_main.len()));
        }
        let container_count = supported_indices.len();
        let params_data = vec![container_count as f32, workgroup_count as f32, 0.0, 0.0];

        let item_bytes = f32s_to_bytes(&item_data);
        let container_bytes = f32s_to_bytes(&container_data);
        let params_bytes = f32s_to_bytes(&params_data);
        let output_bytes_len = total_items * std::mem::size_of::<f32>();

        let items_buffer = self.lab.create_storage_buffer("flex_lines_items", &item_bytes, wgpu::BufferUsages::STORAGE);
        let containers_buffer =
            self.lab.create_storage_buffer("flex_lines_containers", &container_bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.lab.create_storage_buffer(
            "flex_lines_output",
            &vec![0u8; output_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffer =
            self.lab.create_storage_buffer("flex_lines_params", &params_bytes, wgpu::BufferUsages::STORAGE);
        let bind_group = self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flex_lines_research_gpu_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                bind_group_entry(0, &items_buffer),
                bind_group_entry(1, &containers_buffer),
                bind_group_entry(2, &output_buffer),
                bind_group_entry(3, &params_buffer),
            ],
        });

        let mut encoder = self
            .lab
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flex_lines_research_gpu_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes(measure_timestamps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flex_lines_research_gpu_pass"),
                timestamp_writes,
            });
            if workgroup_count > 0 {
                pass.set_pipeline(&self.parallel_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroup_count as u32, 1, 1);
            }
            if serial_count > 0 {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((serial_count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        let staging_buffer = self.lab.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flex_lines_readback"),
            size: output_bytes_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_bytes_len as u64);
        let timestamp_readback = self.lab.encode_timestamp_resolve(&mut encoder, measure_timestamps);
        self.lab.queue.submit([encoder.finish()]);

        let output_receiver = GpuLab::request_map(&staging_buffer);
        let timestamp_receiver = timestamp_readback.as_ref().map(GpuLab::request_map);
        let mapped = self.lab.map_f32_buffer(&staging_buffer, output_bytes_len, output_receiver);
        let gpu_nanoseconds = timestamp_readback.as_ref().and_then(|readback_buffer| {
            let receiver = timestamp_receiver?;
            self.lab.read_timestamps(readback_buffer, receiver)
        });

        for (packed_index, &input_index) in supported_indices.iter().enumerate() {
            let (start, count) = container_item_starts[packed_index];
            let mut line_item_counts = Vec::new();
            let mut current = 0usize;
            for offset in 0..count {
                current += 1;
                if mapped[start + offset] > 0.5 {
                    line_item_counts.push(current);
                    current = 0;
                }
            }
            if current > 0 {
                line_item_counts.push(current);
            }
            results[input_index] = Some(FlexLinesOutput { line_item_counts });
        }
        (results, gpu_nanoseconds)
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}
