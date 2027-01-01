//! wgpu batch candidate for CSS Flexbox 9.7 flexible-length research.
//!
//! One invocation per flex line runs the same one-pass breakpoint solver as the
//! CPU candidate (`flex_research::solve_line_onepass`), with lines dispatched in
//! parallel across the GPU.

use crate::compute::flexbox::research::{FlexItemOutput, FlexLineInput, onepass_supported};
use std::vec::Vec;
use wgpu::util::DeviceExt as _;

const OUTPUT_STRIDE_FLOATS: usize = 2;
const WORKGROUP_SIZE: u32 = 64;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<f32>;

fn clamp_item(value: f32, lo: f32, hi: f32, has_max: f32) -> f32 {
    var result = max(value, lo);
    if (has_max > 0.5) {
        result = min(result, hi);
    }
    return max(result, 0.0);
}

fn event_position(base: u32, index: u32) -> f32 {
    return scratch[base + index * 2u];
}

fn swap_events(base: u32, left: u32, right: u32) {
    let left_position = scratch[base + left * 2u];
    let left_delta = scratch[base + left * 2u + 1u];
    let right_position = scratch[base + right * 2u];
    let right_delta = scratch[base + right * 2u + 1u];
    scratch[base + left * 2u] = right_position;
    scratch[base + left * 2u + 1u] = right_delta;
    scratch[base + right * 2u] = left_position;
    scratch[base + right * 2u + 1u] = left_delta;
}

fn sift_down(base: u32, len: u32, start: u32) {
    var root = start;
    loop {
        let child = root * 2u + 1u;
        if (child >= len) {
            break;
        }
        var swap_index = root;
        if (event_position(base, swap_index) < event_position(base, child)) {
            swap_index = child;
        }
        if (child + 1u < len && event_position(base, swap_index) < event_position(base, child + 1u)) {
            swap_index = child + 1u;
        }
        if (swap_index == root) {
            break;
        }
        swap_events(base, root, swap_index);
        root = swap_index;
    }
}

fn insertion_sort_events(base: u32, len: u32) {
    for (var i: u32 = 1u; i < len; i = i + 1u) {
        let key_position = scratch[base + i * 2u];
        let key_delta = scratch[base + i * 2u + 1u];
        var j = i;
        loop {
            if (j == 0u) {
                break;
            }
            let previous_position = scratch[base + (j - 1u) * 2u];
            if (previous_position <= key_position) {
                break;
            }
            scratch[base + j * 2u] = previous_position;
            scratch[base + j * 2u + 1u] = scratch[base + (j - 1u) * 2u + 1u];
            j = j - 1u;
        }
        scratch[base + j * 2u] = key_position;
        scratch[base + j * 2u + 1u] = key_delta;
    }
}

fn heap_sort_events(base: u32, len: u32) {
    var start = len / 2u;
    loop {
        if (start == 0u) {
            break;
        }
        start = start - 1u;
        sift_down(base, len, start);
    }
    var end = len;
    loop {
        if (end <= 1u) {
            break;
        }
        end = end - 1u;
        swap_events(base, 0u, end);
        sift_down(base, end, 0u);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let line_index = global_id.x;
    let line_count = u32(params[0]);
    if (line_index >= line_count) {
        return;
    }
    let max_events = u32(params[1]);
    let line_base = line_index * 4u;
    let start = u32(lines[line_base]);
    let count = u32(lines[line_base + 1u]);
    let inner = lines[line_base + 2u];
    let event_base = line_index * max_events * 2u;

    var initial_total = 0.0;
    var initial_slope = 0.0;
    var initial_active = 0i;
    var event_len = 0u;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (start + i) * 8u;
        let basis = items[base];
        let grow = items[base + 1u];
        let lo = items[base + 2u];
        let hi = items[base + 3u];
        let has_max = items[base + 4u];
        initial_total = initial_total + clamp_item(basis, lo, hi, has_max);
        var below_max_at_zero = true;
        if (has_max > 0.5 && basis >= hi) {
            below_max_at_zero = false;
        }
        if (basis >= lo && below_max_at_zero) {
            initial_slope = initial_slope + grow;
            initial_active = initial_active + 1i;
        }
        if (basis < lo) {
            let position = (lo - basis) / grow;
            if (position >= 0.0) {
                scratch[event_base + event_len * 2u] = position;
                scratch[event_base + event_len * 2u + 1u] = grow;
                event_len = event_len + 1u;
            }
        }
        if (has_max > 0.5 && basis < hi) {
            let position = (hi - basis) / grow;
            if (position >= 0.0) {
                scratch[event_base + event_len * 2u] = position;
                scratch[event_base + event_len * 2u + 1u] = -grow;
                event_len = event_len + 1u;
            }
        }
    }

    if (event_len <= 16u) {
        insertion_sort_events(event_base, event_len);
    } else {
        heap_sort_events(event_base, event_len);
    }

    var previous_position = 0.0;
    var current_total = initial_total;
    var current_slope = initial_slope;
    var current_active = initial_active;
    var selected = 0.0;
    var selected_total = initial_total;
    var selected_slope = initial_slope;
    var selected_active = initial_active;
    var event_index = 0u;
    var lambda = 0.0;
    var resolved = false;
    loop {
        if (event_index >= event_len) {
            break;
        }
        let position = scratch[event_base + event_index * 2u];
        let total_at_position = current_total + current_slope * (position - previous_position);
        var slope_delta = 0.0;
        var active_delta = 0i;
        loop {
            if (event_index >= event_len) {
                break;
            }
            let next_position = scratch[event_base + event_index * 2u];
            if (next_position != position) {
                break;
            }
            let delta = scratch[event_base + event_index * 2u + 1u];
            slope_delta = slope_delta + delta;
            if (delta > 0.0) {
                active_delta = active_delta + 1i;
            } else if (delta < 0.0) {
                active_delta = active_delta - 1i;
            }
            event_index = event_index + 1u;
        }
        let slope_after = current_slope + slope_delta;
        let active_after = current_active + active_delta;
        if (total_at_position <= inner) {
            selected = position;
            selected_total = total_at_position;
            selected_slope = slope_after;
            selected_active = active_after;
            current_total = total_at_position;
            current_slope = slope_after;
            current_active = active_after;
            previous_position = position;
        } else {
            if (current_active > 0i) {
                lambda = previous_position + (inner - current_total) / current_slope;
            } else {
                lambda = previous_position;
            }
            resolved = true;
            break;
        }
    }
    if (!resolved) {
        if (selected_active > 0i) {
            lambda = selected + (inner - selected_total) / selected_slope;
        } else {
            lambda = selected;
        }
    }

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (start + i) * 8u;
        let resolved_size = clamp_item(
            items[base] + lambda * items[base + 1u],
            items[base + 2u],
            items[base + 3u],
            items[base + 4u],
        );
        let output_base = (start + i) * 2u;
        output[output_base] = resolved_size;
        output[output_base + 1u] = resolved_size;
    }
}
"#;

/// Maximum items per line handled by the workgroup-per-line parallel shader.
const PARALLEL_MAX_ITEMS: usize = 128;
/// Minimum line length for selecting the workgroup-per-line kernel in `Auto`.
const PARALLEL_MIN_ITEMS: usize = 80;

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFlexKernel {
    /// Choose workgroup-per-line for batches whose lines are 80..=128 items,
    /// serial-per-line otherwise.
    Auto,
    /// One invocation per line with a serial event sweep.
    SerialPerLine,
    /// One workgroup per line with parallel event generation, sort and scan.
    WorkgroupPerLine,
}

/// Parallel workgroup-per-line shader: items generate breakpoint events in
/// parallel, a bitonic sort orders them, block prefix scans produce the total
/// size at every breakpoint, and an atomic max picks the largest fitting event
/// before solving for the shared lambda.
const PARALLEL_SHADER: &str = r#"
const MAX_EVENTS: u32 = 256u;
const WORKGROUP_LANES: u32 = 64u;
const VALUES_PER_LANE: u32 = 4u;
const INF_POSITION: f32 = 3.4028234663852886e38;

@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<f32>;

var<workgroup> positions: array<f32, 256>;
var<workgroup> deltas: array<f32, 256>;
var<workgroup> prefix_delta: array<f32, 256>;
var<workgroup> prefix_count: array<i32, 256>;
var<workgroup> prefix_area: array<f32, 256>;
var<workgroup> lane_totals: array<f32, 64>;
var<workgroup> lane_count_totals: array<i32, 64>;
var<workgroup> reduce_total: array<f32, 64>;
var<workgroup> reduce_slope: array<f32, 64>;
var<workgroup> reduce_count: array<i32, 64>;
var<workgroup> event_len_shared: u32;
var<workgroup> event_counter: atomic<u32>;
var<workgroup> best_index: atomic<u32>;

fn clamp_item(value: f32, lo: f32, hi: f32, has_max: f32) -> f32 {
    var result = max(value, lo);
    if (has_max > 0.5) {
        result = min(result, hi);
    }
    return max(result, 0.0);
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lane = local_id.x;
    let line_index = workgroup_id.x;
    let line_count = u32(params[0]);
    if (line_index >= line_count) {
        return;
    }

    for (var index: u32 = lane; index < MAX_EVENTS; index = index + WORKGROUP_LANES) {
        positions[index] = INF_POSITION;
        deltas[index] = 0.0;
    }
    if (lane == 0u) {
        atomicStore(&event_counter, 0u);
        atomicStore(&best_index, 0u);
        event_len_shared = 0u;
    }
    workgroupBarrier();

    let line_base = line_index * 4u;
    let start = u32(lines[line_base]);
    let count = u32(lines[line_base + 1u]);
    let inner = lines[line_base + 2u];

    var partial_total = 0.0;
    var partial_slope = 0.0;
    var partial_count = 0i;
    for (var item_index: u32 = lane; item_index < count; item_index = item_index + WORKGROUP_LANES) {
        let base = (start + item_index) * 8u;
        let basis = items[base];
        let grow = items[base + 1u];
        let lo = items[base + 2u];
        let hi = items[base + 3u];
        let has_max = items[base + 4u];
        partial_total = partial_total + clamp_item(basis, lo, hi, has_max);
        var below_max_at_zero = true;
        if (has_max > 0.5 && basis >= hi) {
            below_max_at_zero = false;
        }
        if (basis >= lo && below_max_at_zero) {
            partial_slope = partial_slope + grow;
            partial_count = partial_count + 1i;
        }
        if (basis < lo) {
            let position = (lo - basis) / grow;
            if (position >= 0.0) {
                let slot = atomicAdd(&event_counter, 1u);
                positions[slot] = position;
                deltas[slot] = grow;
            }
        }
        if (has_max > 0.5 && basis < hi) {
            let position = (hi - basis) / grow;
            if (position >= 0.0) {
                let slot = atomicAdd(&event_counter, 1u);
                positions[slot] = position;
                deltas[slot] = -grow;
            }
        }
    }

    reduce_total[lane] = partial_total;
    reduce_slope[lane] = partial_slope;
    reduce_count[lane] = partial_count;
    workgroupBarrier();
    if (lane == 0u) {
        // Publish the event count through a plain workgroup variable so it can
        // be read in uniform control flow; the atomic load is not uniform.
        event_len_shared = atomicLoad(&event_counter);
    }
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            reduce_total[lane] = reduce_total[lane] + reduce_total[lane + stride];
            reduce_slope[lane] = reduce_slope[lane] + reduce_slope[lane + stride];
            reduce_count[lane] = reduce_count[lane] + reduce_count[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let initial_total = reduce_total[0];
    let initial_slope = reduce_slope[0];
    let initial_count = reduce_count[0];
    let event_len = workgroupUniformLoad(&event_len_shared);

    var lambda = 0.0;
    if (event_len == 0u) {
        if (initial_count > 0i) {
            lambda = (inner - initial_total) / initial_slope;
        } else {
            lambda = 0.0;
        }
    } else {
        var sort_len = 2u;
        loop {
            if (sort_len >= event_len) {
                break;
            }
            sort_len = sort_len * 2u;
        }

        // Bitonic sort of (position, delta) event pairs.
        var k = 2u;
        loop {
            if (k > sort_len) {
                break;
            }
            var j = k >> 1u;
            loop {
                if (j == 0u) {
                    break;
                }
                for (var index: u32 = lane; index < sort_len; index = index + WORKGROUP_LANES) {
                    let other = index ^ j;
                    if (other > index) {
                        let ascending = (index & k) == 0u;
                        let a = positions[index];
                        let b = positions[other];
                        let should_swap = (ascending && a > b) || (!ascending && a < b);
                        if (should_swap) {
                            positions[index] = b;
                            positions[other] = a;
                            let delta_a = deltas[index];
                            deltas[index] = deltas[other];
                            deltas[other] = delta_a;
                        }
                    }
                }
                workgroupBarrier();
                j = j >> 1u;
            }
            k = k << 1u;
        }

        // Inclusive prefix scans of slope deltas and the number of growing
        // items: each lane owns VALUES_PER_LANE contiguous slots, sums locally
        // in registers, then one lane-total scan and one offset add.
        let block_base = lane * VALUES_PER_LANE;
        var values: array<f32, 4>;
        var count_values: array<i32, 4>;
        var running = 0.0;
        var running_count = 0i;
        for (var slot: u32 = 0u; slot < VALUES_PER_LANE; slot = slot + 1u) {
            let index = block_base + slot;
            let delta = deltas[index];
            running = running + delta;
            values[slot] = running;
            if (delta > 0.0) {
                running_count = running_count + 1i;
            } else if (delta < 0.0) {
                running_count = running_count - 1i;
            }
            count_values[slot] = running_count;
        }
        lane_totals[lane] = running;
        lane_count_totals[lane] = running_count;
        workgroupBarrier();
        var lane_offset = 0.0;
        var lane_count_offset = 0i;
        for (var previous_lane: u32 = 0u; previous_lane < lane; previous_lane = previous_lane + 1u) {
            lane_offset = lane_offset + lane_totals[previous_lane];
            lane_count_offset = lane_count_offset + lane_count_totals[previous_lane];
        }
        for (var slot: u32 = 0u; slot < VALUES_PER_LANE; slot = slot + 1u) {
            let index = block_base + slot;
            prefix_delta[index] = values[slot] + lane_offset;
            prefix_count[index] = count_values[slot] + lane_count_offset;
        }
        workgroupBarrier();

        // Area under the piecewise-linear total-size curve up to each event.
        var area_running = 0.0;
        for (var slot: u32 = 0u; slot < VALUES_PER_LANE; slot = slot + 1u) {
            let index = block_base + slot;
            var contribution = 0.0;
            if (index < event_len) {
                var previous_position = 0.0;
                var previous_prefix = 0.0;
                if (index > 0u) {
                    previous_position = positions[index - 1u];
                    previous_prefix = prefix_delta[index - 1u];
                }
                let gap = positions[index] - previous_position;
                let slope_before = initial_slope + previous_prefix;
                contribution = slope_before * gap;
            }
            area_running = area_running + contribution;
            values[slot] = area_running;
        }
        lane_totals[lane] = area_running;
        workgroupBarrier();
        lane_offset = 0.0;
        for (var previous_lane: u32 = 0u; previous_lane < lane; previous_lane = previous_lane + 1u) {
            lane_offset = lane_offset + lane_totals[previous_lane];
        }
        for (var slot: u32 = 0u; slot < VALUES_PER_LANE; slot = slot + 1u) {
            prefix_area[block_base + slot] = values[slot] + lane_offset;
        }
        workgroupBarrier();

        // Pick the largest fitting event index.
        for (var index: u32 = lane; index < event_len; index = index + WORKGROUP_LANES) {
            let total_at_event = initial_total + prefix_area[index];
            if (total_at_event <= inner) {
                atomicMax(&best_index, index + 1u);
            }
        }
        workgroupBarrier();
        let encoded_index = atomicLoad(&best_index);
        if (encoded_index == 0u) {
            if (initial_count > 0i) {
                lambda = (inner - initial_total) / initial_slope;
            } else {
                lambda = 0.0;
            }
        } else {
            let selected_index = encoded_index - 1u;
            let selected = positions[selected_index];
            let selected_total = initial_total + prefix_area[selected_index];
            let selected_slope = initial_slope + prefix_delta[selected_index];
            let selected_count = initial_count + prefix_count[selected_index];
            if (selected_count > 0i) {
                lambda = selected + (inner - selected_total) / selected_slope;
            } else {
                lambda = selected;
            }
        }
    }

    for (var item_index: u32 = lane; item_index < count; item_index = item_index + WORKGROUP_LANES) {
        let base = (start + item_index) * 8u;
        let resolved_size = clamp_item(
            items[base] + lambda * items[base + 1u],
            items[base + 2u],
            items[base + 3u],
            items[base + 4u],
        );
        let output_base = (start + item_index) * 2u;
        output[output_base] = resolved_size;
        output[output_base + 1u] = resolved_size;
    }
}
"#;

/// A wgpu device and pipeline that solve batches of supported flex lines.
pub struct GpuFlexSolver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    parallel_pipeline: wgpu::ComputePipeline,
    parallel_bind_group_layout: wgpu::BindGroupLayout,
    query_set: Option<wgpu::QuerySet>,
}

impl GpuFlexSolver {
    /// Create a headless wgpu device and the one-pass compute pipeline.
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|error| format!("request_adapter failed: {error}"))?;
        let has_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("flex_research_gpu"),
            required_features: if has_timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            ..Default::default()
        }))
        .map_err(|error| format!("request_device failed: {error}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flex_research_gpu_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flex_research_gpu_bind_group_layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flex_research_gpu_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flex_research_gpu_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let parallel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flex_research_gpu_parallel_shader"),
            source: wgpu::ShaderSource::Wgsl(PARALLEL_SHADER.into()),
        });
        let parallel_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flex_research_gpu_parallel_bind_group_layout"),
            entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true)],
        });
        let parallel_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flex_research_gpu_parallel_pipeline_layout"),
            bind_group_layouts: &[Some(&parallel_bind_group_layout)],
            immediate_size: 0,
        });
        let parallel_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flex_research_gpu_parallel_pipeline"),
            layout: Some(&parallel_pipeline_layout),
            module: &parallel_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let query_set = if has_timestamps {
            Some(device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("flex_research_gpu_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }))
        } else {
            None
        };

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            parallel_pipeline,
            parallel_bind_group_layout,
            query_set,
        })
    }

    /// Solve every supported line in `inputs`; unsupported lines return `None`.
    pub fn solve_batch(&self, inputs: &[FlexLineInput]) -> Vec<Option<Vec<FlexItemOutput>>> {
        self.solve_batch_impl(inputs, false, GpuFlexKernel::Auto).0
    }

    /// Solve every supported line and report the GPU compute-pass time in nanoseconds.
    ///
    /// The timing excludes host marshalling, buffer creation, upload, and readback.
    /// Returns `None` for the timing when timestamp queries are unavailable.
    pub fn solve_batch_timed(&self, inputs: &[FlexLineInput]) -> (Vec<Option<Vec<FlexItemOutput>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuFlexKernel::Auto)
    }

    /// Solve every supported line with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[FlexLineInput],
        kernel: GpuFlexKernel,
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    /// Shared implementation for the solve entry points.
    fn solve_batch_impl(
        &self,
        inputs: &[FlexLineInput],
        measure_timestamps: bool,
        kernel: GpuFlexKernel,
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Option<f64>) {
        let mut results: Vec<Option<Vec<FlexItemOutput>>> = vec![None; inputs.len()];
        let mut supported_indices = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            if onepass_supported(input) {
                supported_indices.push(index);
            }
        }
        if supported_indices.is_empty() {
            return (results, None);
        }
        let measure_timestamps = measure_timestamps && self.query_set.is_some();

        let mut item_data: Vec<f32> = Vec::new();
        let mut line_data: Vec<f32> = Vec::new();
        let mut line_item_starts: Vec<(usize, usize)> = Vec::with_capacity(supported_indices.len());
        let mut total_items = 0usize;
        let mut max_items = 0usize;
        let mut min_items = usize::MAX;
        for &index in &supported_indices {
            let line = &inputs[index];
            let start = total_items;
            max_items = max_items.max(line.items.len());
            min_items = min_items.min(line.items.len());
            for item in &line.items {
                item_data.push(item.flex_basis);
                item_data.push(item.flex_grow);
                item_data.push(item.min_main);
                item_data.push(item.max_main.unwrap_or(0.0));
                item_data.push(if item.max_main.is_some() { 1.0 } else { 0.0 });
                item_data.push(0.0);
                item_data.push(0.0);
                item_data.push(0.0);
                total_items += 1;
            }
            line_data.push(start as f32);
            line_data.push(line.items.len() as f32);
            line_data.push(line.inner_main_size.unwrap_or(0.0));
            line_data.push(0.0);
            line_item_starts.push((start, line.items.len()));
        }
        let line_count = supported_indices.len();
        let max_events = max_items * 2;
        let params_data = vec![line_count as f32, max_events as f32];

        let item_bytes = f32s_to_bytes(&item_data);
        let line_bytes = f32s_to_bytes(&line_data);
        let params_bytes = f32s_to_bytes(&params_data);
        let output_bytes_len = total_items * OUTPUT_STRIDE_FLOATS * std::mem::size_of::<f32>();
        let scratch_bytes_len = line_count * max_events * 2 * std::mem::size_of::<f32>();

        let items_buffer = self.create_storage_buffer("items", &item_bytes, wgpu::BufferUsages::STORAGE);
        let lines_buffer = self.create_storage_buffer("lines", &line_bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.create_storage_buffer(
            "output",
            &vec![0u8; output_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let use_parallel = match kernel {
            GpuFlexKernel::Auto => max_items <= PARALLEL_MAX_ITEMS && min_items >= PARALLEL_MIN_ITEMS,
            GpuFlexKernel::SerialPerLine => false,
            GpuFlexKernel::WorkgroupPerLine => max_items <= PARALLEL_MAX_ITEMS,
        };
        let scratch_buffer = if use_parallel {
            None
        } else {
            Some(self.create_storage_buffer("scratch", &vec![0u8; scratch_bytes_len], wgpu::BufferUsages::STORAGE))
        };
        let params_buffer = self.create_storage_buffer("params", &params_bytes, wgpu::BufferUsages::STORAGE);

        let bind_group = if use_parallel {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flex_research_gpu_parallel_bind_group"),
                layout: &self.parallel_bind_group_layout,
                entries: &[
                    bind_group_entry(0, &items_buffer),
                    bind_group_entry(1, &lines_buffer),
                    bind_group_entry(2, &output_buffer),
                    bind_group_entry(3, &params_buffer),
                ],
            })
        } else {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flex_research_gpu_bind_group"),
                layout: &self.bind_group_layout,
                entries: &[
                    bind_group_entry(0, &items_buffer),
                    bind_group_entry(1, &lines_buffer),
                    bind_group_entry(2, &output_buffer),
                    bind_group_entry(3, scratch_buffer.as_ref().expect("serial scratch buffer")),
                    bind_group_entry(4, &params_buffer),
                ],
            })
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flex_research_gpu_encoder") });
        {
            let timestamp_writes = if measure_timestamps {
                self.query_set.as_ref().map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                })
            } else {
                None
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flex_research_gpu_pass"),
                timestamp_writes,
            });
            if use_parallel {
                pass.set_pipeline(&self.parallel_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(line_count as u32, 1, 1);
            } else {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((line_count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flex_research_gpu_readback"),
            size: output_bytes_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_bytes_len as u64);

        let timestamp_buffers = if measure_timestamps {
            let resolve_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flex_research_gpu_timestamp_resolve"),
                size: 256,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flex_research_gpu_timestamp_readback"),
                size: 256,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(query_set) = &self.query_set {
                encoder.resolve_query_set(query_set, 0..2, &resolve_buffer, 0);
                encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, 16);
            }
            Some((resolve_buffer, readback_buffer))
        } else {
            None
        };
        self.queue.submit([encoder.finish()]);

        let (sender, receiver) = std::sync::mpsc::channel();
        staging_buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let timestamp_receiver = timestamp_buffers.as_ref().map(|(_, readback_buffer)| {
            let (sender, receiver) = std::sync::mpsc::channel();
            readback_buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            receiver
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("device poll failed");
        receiver.recv().expect("map_async callback channel closed").expect("output buffer mapping failed");
        let mapped = {
            let mapped_range = staging_buffer.slice(..).get_mapped_range().expect("mapped range available");
            bytes_to_f32s(&mapped_range)
        };
        staging_buffer.unmap();
        let gpu_nanoseconds = timestamp_buffers.as_ref().and_then(|(_, readback_buffer)| {
            let receiver = timestamp_receiver.as_ref()?;
            receiver.recv().ok()?.ok()?;
            let timestamps = {
                let mapped_range = readback_buffer.slice(..16).get_mapped_range().expect("timestamp range available");
                let mut bytes = [0u8; 16];
                bytes.copy_from_slice(&mapped_range);
                [
                    u64::from_ne_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                    ]),
                    u64::from_ne_bytes([
                        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
                    ]),
                ]
            };
            readback_buffer.unmap();
            let ticks = timestamps[1].wrapping_sub(timestamps[0]);
            Some(ticks as f64 * f64::from(self.queue.get_timestamp_period()))
        });

        for (supported_index, &input_index) in supported_indices.iter().enumerate() {
            let (start, count) = line_item_starts[supported_index];
            let mut outputs = Vec::with_capacity(count);
            for offset in 0..count {
                let output_base = (start + offset) * OUTPUT_STRIDE_FLOATS;
                outputs.push(FlexItemOutput {
                    target_main: mapped[output_base],
                    outer_target_main: mapped[output_base + 1],
                });
            }
            results[input_index] = Some(outputs);
        }
        (results, gpu_nanoseconds)
    }

    fn create_storage_buffer(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = bytes.len().max(4) as u64;
        let aligned = size.div_ceil(4) * 4;
        let mut padded = bytes.to_vec();
        padded.resize(aligned as usize, 0);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage,
        })
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_group_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}

fn f32s_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect()
}
