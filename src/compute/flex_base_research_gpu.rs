//! wgpu batch candidate for CSS Flexbox §9.2 flex base sizes on the
//! fully-definite prepared domain (definite used flex basis and definite style
//! minimum main size). Containers are flattened into item buffers and solved
//! either one invocation per item or one workgroup per container.

use crate::compute::flex_base_research::{
    FlexBaseContainerInput, FlexBaseItemOutput, fast_path_fields, research_supported,
};
use crate::compute::research_gpu::{GpuLab, bind_group_entry, f32s_to_bytes, storage_entry};
use std::vec::Vec;

const WORKGROUP_SIZE: u32 = 64;
const PARALLEL_MIN_ITEMS: usize = usize::MAX;

const SERIAL_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> containers: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

fn solve_item(idx: u32) {
    let base = items[idx * 8u];
    let style_min = items[idx * 8u + 1u];
    let tmin = items[idx * 8u + 2u];
    let tmax = items[idx * 8u + 3u];
    let has_max = items[idx * 8u + 4u];
    let pbs = items[idx * 8u + 5u];
    let margin = items[idx * 8u + 6u];
    let has_tmin = items[idx * 8u + 7u];

    let flex_basis = max(base, pbs);
    let inner_basis = flex_basis - pbs;
    var hypo_min = max(style_min, pbs);
    if (has_tmin > 0.5) {
        hypo_min = max(hypo_min, tmin);
    }
    var hypo = flex_basis;
    if (has_max > 0.5) {
        hypo = min(hypo, tmax);
    }
    hypo = max(hypo, hypo_min);
    output[idx * 5u] = flex_basis;
    output[idx * 5u + 1u] = inner_basis;
    output[idx * 5u + 2u] = style_min;
    output[idx * 5u + 3u] = hypo;
    output[idx * 5u + 4u] = hypo + margin;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x + u32(params[1]);
    if (idx >= u32(params[0])) {
        return;
    }
    solve_item(idx);
}
"#;

const WORKGROUP_SHADER: &str = r#"
const WORKGROUP_LANES: u32 = 64u;
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> containers: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

fn solve_item(idx: u32) {
    let base = items[idx * 8u];
    let style_min = items[idx * 8u + 1u];
    let tmin = items[idx * 8u + 2u];
    let tmax = items[idx * 8u + 3u];
    let has_max = items[idx * 8u + 4u];
    let pbs = items[idx * 8u + 5u];
    let margin = items[idx * 8u + 6u];
    let has_tmin = items[idx * 8u + 7u];

    let flex_basis = max(base, pbs);
    let inner_basis = flex_basis - pbs;
    var hypo_min = max(style_min, pbs);
    if (has_tmin > 0.5) {
        hypo_min = max(hypo_min, tmin);
    }
    var hypo = flex_basis;
    if (has_max > 0.5) {
        hypo = min(hypo, tmax);
    }
    hypo = max(hypo, hypo_min);
    output[idx * 5u] = flex_basis;
    output[idx * 5u + 1u] = inner_basis;
    output[idx * 5u + 2u] = style_min;
    output[idx * 5u + 3u] = hypo;
    output[idx * 5u + 4u] = hypo + margin;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let container_index = workgroup_id.x;
    if (container_index >= u32(params[2])) {
        return;
    }
    let start = u32(containers[container_index * 4u]);
    let count = u32(containers[container_index * 4u + 1u]);
    let lane = local_id.x;
    var i = lane;
    loop {
        if (i >= count) {
            break;
        }
        solve_item(start + i);
        i = i + WORKGROUP_LANES;
    }
}
"#;

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFlexBaseKernel {
    /// Use serial-per-item dispatch; workgroup-per-container measured slower
    /// at every tested container size because a base-size item has no
    /// intra-item parallelism.
    Auto,
    /// One invocation per item.
    SerialPerItem,
    /// One workgroup per container, with lanes resolving items in parallel.
    WorkgroupPerContainer,
}

/// A wgpu device and pipelines that solve batches of supported flex containers.
pub struct GpuFlexBaseSolver {
    lab: GpuLab,
    pipeline: wgpu::ComputePipeline,
    parallel_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) struct FlexBasePipelines {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) parallel_pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) fn create_flex_base_pipelines(device: &wgpu::Device) -> FlexBasePipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flex_base_research_gpu_bind_group_layout"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true)],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flex_base_research_gpu_pipeline_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = create_pipeline(device, &pipeline_layout, "flex_base_research_gpu_serial", SERIAL_SHADER);
    let parallel_pipeline =
        create_pipeline(device, &pipeline_layout, "flex_base_research_gpu_workgroup", WORKGROUP_SHADER);
    FlexBasePipelines { pipeline, parallel_pipeline, bind_group_layout }
}

impl GpuFlexBaseSolver {
    /// Create a headless wgpu device and the flex base-size pipelines.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new("flex_base_research_gpu")?;
        let FlexBasePipelines { pipeline, parallel_pipeline, bind_group_layout } =
            create_flex_base_pipelines(&lab.device);
        Ok(Self { lab, pipeline, parallel_pipeline, bind_group_layout })
    }

    /// Solve every supported container; unsupported containers return `None`.
    pub fn solve_batch(&self, inputs: &[FlexBaseContainerInput]) -> Vec<Option<Vec<FlexBaseItemOutput>>> {
        self.solve_batch_impl(inputs, false, GpuFlexBaseKernel::Auto).0
    }

    /// Solve every supported container and report the GPU compute-pass time in nanoseconds.
    pub fn solve_batch_timed(
        &self,
        inputs: &[FlexBaseContainerInput],
    ) -> (Vec<Option<Vec<FlexBaseItemOutput>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuFlexBaseKernel::Auto)
    }

    /// Solve every supported container with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[FlexBaseContainerInput],
        kernel: GpuFlexBaseKernel,
    ) -> (Vec<Option<Vec<FlexBaseItemOutput>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    fn solve_batch_impl(
        &self,
        inputs: &[FlexBaseContainerInput],
        measure_timestamps: bool,
        kernel: GpuFlexBaseKernel,
    ) -> (Vec<Option<Vec<FlexBaseItemOutput>>>, Option<f64>) {
        let mut results: Vec<Option<Vec<FlexBaseItemOutput>>> = vec![None; inputs.len()];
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
            let item_count = inputs[index].items.len();
            let use_workgroup = match kernel {
                GpuFlexBaseKernel::Auto => item_count >= PARALLEL_MIN_ITEMS,
                GpuFlexBaseKernel::SerialPerItem => false,
                GpuFlexBaseKernel::WorkgroupPerContainer => true,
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
        let mut container_data: Vec<f32> = Vec::new();
        let mut container_item_starts: Vec<(usize, usize)> = Vec::with_capacity(supported_indices.len());
        let mut total_items = 0usize;
        let mut workgroup_item_count = 0usize;
        for (packed_index, &index) in supported_indices.iter().enumerate() {
            let container = &inputs[index];
            let start = total_items;
            for item in &container.items {
                let fields = fast_path_fields(container, item).expect("supported container has supported items");
                item_data.push(fields.basis);
                item_data.push(fields.style_min_main);
                item_data.push(fields.transferred_min_main.unwrap_or(0.0));
                match fields.transferred_max_main {
                    Some(max) => {
                        item_data.push(max);
                        item_data.push(1.0);
                    }
                    None => {
                        item_data.push(0.0);
                        item_data.push(0.0);
                    }
                }
                item_data.push(fields.padding_border_sum);
                item_data.push(fields.margin_main);
                item_data.push(if fields.transferred_min_main.is_some() { 1.0 } else { 0.0 });
                total_items += 1;
            }
            if packed_index < workgroup_count {
                container_data.push(start as f32);
                container_data.push(container.items.len() as f32);
                container_data.push(0.0);
                container_data.push(0.0);
                workgroup_item_count += container.items.len();
            }
            container_item_starts.push((start, container.items.len()));
        }
        let params_data = vec![total_items as f32, workgroup_item_count as f32, workgroup_count as f32, 0.0];

        let item_bytes = f32s_to_bytes(&item_data);
        let container_bytes = f32s_to_bytes(&container_data);
        let params_bytes = f32s_to_bytes(&params_data);
        let output_floats = total_items * 5;
        let output_bytes_len = output_floats * std::mem::size_of::<f32>();

        let items_buffer = self.lab.create_storage_buffer("flex_base_items", &item_bytes, wgpu::BufferUsages::STORAGE);
        let containers_buffer =
            self.lab.create_storage_buffer("flex_base_containers", &container_bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.lab.create_storage_buffer(
            "flex_base_output",
            &vec![0u8; output_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffer =
            self.lab.create_storage_buffer("flex_base_params", &params_bytes, wgpu::BufferUsages::STORAGE);
        let bind_group = self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flex_base_research_gpu_bind_group"),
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
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flex_base_research_gpu_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes(measure_timestamps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flex_base_research_gpu_pass"),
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
                let serial_items = total_items - workgroup_item_count;
                pass.dispatch_workgroups((serial_items as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        let staging_buffer = self.lab.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flex_base_readback"),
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
            let mut outputs = Vec::with_capacity(count);
            for offset in 0..count {
                let base = (start + offset) * 5;
                outputs.push(FlexBaseItemOutput {
                    flex_basis: mapped[base],
                    inner_flex_basis: mapped[base + 1],
                    flex_basis_is_definite: true,
                    resolved_minimum_main_size: mapped[base + 2],
                    hypothetical_inner_main: mapped[base + 3],
                    hypothetical_outer_main: mapped[base + 4],
                });
            }
            results[input_index] = Some(outputs);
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
