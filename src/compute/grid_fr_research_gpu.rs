//! wgpu batch candidate for CSS Grid 1 §11.7 flexible-track expansion with a
//! definite available space. Axes are packed into storage buffers and solved
//! either serially per axis or with one 64-lane workgroup per axis.
#![allow(clippy::missing_docs_in_private_items)]

use crate::compute::grid::grid_fr_research::{GridFrAxisInput, research_supported};
use crate::compute::research_gpu::{GpuLab, bind_group_entry, f32s_to_bytes, storage_entry};
use std::vec::Vec;

const WORKGROUP_SIZE: u32 = 64;
const PARALLEL_MIN_TRACKS: usize = 128;

const SERIAL_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> tracks: array<f32>;
@group(0) @binding(1) var<storage, read> axes: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let axis_index = global_id.x + u32(params[1]);
    let axis_count = u32(params[0]);
    if (axis_index >= axis_count) {
        return;
    }
    let line_base = axis_index * 4u;
    let start = u32(axes[line_base]);
    let count = u32(axes[line_base + 1u]);
    let available = axes[line_base + 2u];

    var fr = 0.0;
    var hyp = 0.0;
    var first = true;
    var round = 0u;
    loop {
        var used = 0.0;
        var naive_flex_sum = 0.0;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let base_idx = (start + i) * 4u;
            let base = tracks[base_idx];
            let factor = tracks[base_idx + 1u];
            let is_flex = tracks[base_idx + 2u];
            var is_growing = false;
            if (is_flex > 0.5 && factor > 0.0) {
                if (first) {
                    is_growing = true;
                } else {
                    is_growing = factor * hyp >= base;
                }
            }
            if (is_growing) {
                naive_flex_sum = naive_flex_sum + factor;
            } else {
                used = used + base;
            }
        }
        let leftover = available - used;
        let factor_sum = max(naive_flex_sum, 1.0);
        let next = leftover / factor_sum;

        var valid = true;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let base_idx = (start + i) * 4u;
            let base = tracks[base_idx];
            let factor = tracks[base_idx + 1u];
            let is_flex = tracks[base_idx + 2u];
            if (is_flex > 0.5 && factor > 0.0) {
                let satisfied_now = factor * next >= base;
                var was_inactive = false;
                if (!first) {
                    was_inactive = factor * hyp < base;
                }
                if (!satisfied_now && !was_inactive) {
                    valid = false;
                }
            }
        }

        hyp = next;
        first = false;
        round = round + 1u;
        if (valid || round >= count + 1u) {
            fr = next;
            break;
        }
    }

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base_idx = (start + i) * 4u;
        let base = tracks[base_idx];
        let factor = tracks[base_idx + 1u];
        let is_flex = tracks[base_idx + 2u];
        var resolved = base;
        if (is_flex > 0.5) {
            resolved = max(base, factor * fr);
        }
        output[start + i] = resolved;
    }
}
"#;

const WORKGROUP_SHADER: &str = r#"
const WORKGROUP_LANES: u32 = 64u;
@group(0) @binding(0) var<storage, read> tracks: array<f32>;
@group(0) @binding(1) var<storage, read> axes: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

var<workgroup> line_start: u32;
var<workgroup> line_track_count: u32;
var<workgroup> line_available: f32;
var<workgroup> hyp_shared: f32;
var<workgroup> prev_hyp_shared: f32;
var<workgroup> done_shared: u32;
var<workgroup> lane_used: array<f32, 64>;
var<workgroup> lane_flex: array<f32, 64>;
var<workgroup> lane_invalid: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lane = local_id.x;
    let axis_index = workgroup_id.x;
    let axis_count = u32(params[0]);
    if (axis_index >= axis_count) {
        return;
    }

    if (lane == 0u) {
        let line_base = axis_index * 4u;
        line_start = u32(axes[line_base]);
        line_track_count = u32(axes[line_base + 1u]);
        line_available = axes[line_base + 2u];
        hyp_shared = 0.0;
        prev_hyp_shared = 0.0;
        done_shared = 0u;
    }
    workgroupBarrier();

    let start = workgroupUniformLoad(&line_start);
    let count = workgroupUniformLoad(&line_track_count);
    let available = workgroupUniformLoad(&line_available);

    var round = 0u;
    loop {
        var local_used = 0.0;
        var local_flex = 0.0;
        let selection_hyp = hyp_shared;
        for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
            let base_idx = (start + i) * 4u;
            let base = tracks[base_idx];
            let factor = tracks[base_idx + 1u];
            let is_flex = tracks[base_idx + 2u];
            var is_growing = false;
            if (is_flex > 0.5 && factor > 0.0) {
                if (round == 0u) {
                    is_growing = true;
                } else {
                    is_growing = factor * selection_hyp >= base;
                }
            }
            if (is_growing) {
                local_flex = local_flex + factor;
            } else {
                local_used = local_used + base;
            }
        }
        lane_used[lane] = local_used;
        lane_flex[lane] = local_flex;
        workgroupBarrier();

        if (lane == 0u) {
            var used = 0.0;
            var flex_sum = 0.0;
            for (var l: u32 = 0u; l < WORKGROUP_LANES; l = l + 1u) {
                used = used + lane_used[l];
                flex_sum = flex_sum + lane_flex[l];
            }
            prev_hyp_shared = selection_hyp;
            hyp_shared = (available - used) / max(flex_sum, 1.0);
        }
        workgroupBarrier();

        var local_invalid = 0u;
        let next_hyp = hyp_shared;
        let previous_hyp = prev_hyp_shared;
        for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
            let base_idx = (start + i) * 4u;
            let base = tracks[base_idx];
            let factor = tracks[base_idx + 1u];
            let is_flex = tracks[base_idx + 2u];
            if (is_flex > 0.5 && factor > 0.0) {
                let satisfied_now = factor * next_hyp >= base;
                var was_inactive = false;
                if (round > 0u) {
                    was_inactive = factor * previous_hyp < base;
                }
                if (!satisfied_now && !was_inactive) {
                    local_invalid = 1u;
                }
            }
        }
        lane_invalid[lane] = local_invalid;
        workgroupBarrier();

        if (lane == 0u) {
            var any_invalid = 0u;
            for (var l: u32 = 0u; l < WORKGROUP_LANES; l = l + 1u) {
                any_invalid = any_invalid | lane_invalid[l];
            }
            if (any_invalid == 0u || round + 1u >= count + 1u) {
                done_shared = 1u;
            } else {
                done_shared = 0u;
            }
        }
        workgroupBarrier();
        let done = workgroupUniformLoad(&done_shared);
        round = round + 1u;
        if (done != 0u) {
            break;
        }
    }

    let fr = workgroupUniformLoad(&hyp_shared);
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        let base_idx = (start + i) * 4u;
        let base = tracks[base_idx];
        let factor = tracks[base_idx + 1u];
        let is_flex = tracks[base_idx + 2u];
        var resolved = base;
        if (is_flex > 0.5) {
            resolved = max(base, factor * fr);
        }
        output[start + i] = resolved;
    }
}
"#;

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuGridFrKernel {
    /// Choose workgroup-per-axis for axes with at least 128 tracks and
    /// serial-per-axis for shorter axes.
    Auto,
    /// One invocation per axis running the iterative stock algorithm.
    SerialPerAxis,
    /// One workgroup per axis with parallel track selection and reduction.
    WorkgroupPerAxis,
}

/// A wgpu device and pipelines that solve batches of supported grid axes.
pub struct GpuGridFrSolver {
    lab: GpuLab,
    pipeline: wgpu::ComputePipeline,
    parallel_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) struct GridFrPipelines {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) parallel_pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) fn create_grid_fr_pipelines(device: &wgpu::Device) -> GridFrPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("grid_fr_research_gpu_bind_group_layout"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true)],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("grid_fr_research_gpu_pipeline_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = create_pipeline(device, &pipeline_layout, "grid_fr_research_gpu_serial", SERIAL_SHADER);
    let parallel_pipeline =
        create_pipeline(device, &pipeline_layout, "grid_fr_research_gpu_workgroup", WORKGROUP_SHADER);
    GridFrPipelines { pipeline, parallel_pipeline, bind_group_layout }
}

impl GpuGridFrSolver {
    /// Create a headless wgpu device and the grid flexible-track pipelines.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new("grid_fr_research_gpu")?;
        let GridFrPipelines { pipeline, parallel_pipeline, bind_group_layout } = create_grid_fr_pipelines(&lab.device);
        Ok(Self { lab, pipeline, parallel_pipeline, bind_group_layout })
    }

    /// Solve every supported axis; unsupported axes return `None`.
    pub fn solve_batch(&self, inputs: &[GridFrAxisInput]) -> Vec<Option<Vec<f32>>> {
        self.solve_batch_impl(inputs, false, GpuGridFrKernel::Auto).0
    }

    /// Solve every supported axis and report the GPU compute-pass time in nanoseconds.
    pub fn solve_batch_timed(&self, inputs: &[GridFrAxisInput]) -> (Vec<Option<Vec<f32>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuGridFrKernel::Auto)
    }

    /// Solve every supported axis with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[GridFrAxisInput],
        kernel: GpuGridFrKernel,
    ) -> (Vec<Option<Vec<f32>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    fn solve_batch_impl(
        &self,
        inputs: &[GridFrAxisInput],
        measure_timestamps: bool,
        kernel: GpuGridFrKernel,
    ) -> (Vec<Option<Vec<f32>>>, Option<f64>) {
        let mut results: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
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
            let track_count = inputs[index].tracks.len();
            let use_workgroup = match kernel {
                GpuGridFrKernel::Auto => track_count >= PARALLEL_MIN_TRACKS,
                GpuGridFrKernel::SerialPerAxis => false,
                GpuGridFrKernel::WorkgroupPerAxis => true,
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

        let mut track_data: Vec<f32> = Vec::new();
        let mut axis_data: Vec<f32> = Vec::new();
        let mut axis_track_starts: Vec<(usize, usize)> = Vec::with_capacity(supported_indices.len());
        let mut total_tracks = 0usize;
        for &index in &supported_indices {
            let axis = &inputs[index];
            let start = total_tracks;
            for track in &axis.tracks {
                track_data.push(track.base_size);
                track_data.push(track.flex_factor.unwrap_or(0.0));
                track_data.push(if track.flex_factor.is_some() { 1.0 } else { 0.0 });
                track_data.push(0.0);
                total_tracks += 1;
            }
            axis_data.push(start as f32);
            axis_data.push(axis.tracks.len() as f32);
            axis_data.push(axis.available_space);
            axis_data.push(0.0);
            axis_track_starts.push((start, axis.tracks.len()));
        }
        let axis_count = supported_indices.len();
        let params_data = vec![axis_count as f32, workgroup_count as f32];

        let track_bytes = f32s_to_bytes(&track_data);
        let axis_bytes = f32s_to_bytes(&axis_data);
        let params_bytes = f32s_to_bytes(&params_data);
        let output_bytes_len = total_tracks * std::mem::size_of::<f32>();

        let tracks_buffer = self.lab.create_storage_buffer("grid_fr_tracks", &track_bytes, wgpu::BufferUsages::STORAGE);
        let axes_buffer = self.lab.create_storage_buffer("grid_fr_axes", &axis_bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.lab.create_storage_buffer(
            "grid_fr_output",
            &vec![0u8; output_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffer =
            self.lab.create_storage_buffer("grid_fr_params", &params_bytes, wgpu::BufferUsages::STORAGE);
        let bind_group = self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grid_fr_research_gpu_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                bind_group_entry(0, &tracks_buffer),
                bind_group_entry(1, &axes_buffer),
                bind_group_entry(2, &output_buffer),
                bind_group_entry(3, &params_buffer),
            ],
        });

        let mut encoder = self
            .lab
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("grid_fr_research_gpu_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes(measure_timestamps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grid_fr_research_gpu_pass"),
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
            label: Some("grid_fr_readback"),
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

        for (supported_index, &input_index) in supported_indices.iter().enumerate() {
            let (start, count) = axis_track_starts[supported_index];
            results[input_index] = Some(mapped[start..start + count].to_vec());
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
