//! wgpu batch candidate for CSS Flexbox §9.4 cross size determination on
//! prepared item measurements. Lines are flattened into item/line buffers and
//! solved either one invocation per line or one workgroup per line with
//! parallel item hypothetical/baseline evaluation and max reductions.

use crate::compute::flex_cross_research::{
    FlexCrossContainerInput, FlexCrossItemOutput, FlexCrossLineOutput, FlexCrossOutput, GpuFlexCrossItemFields,
    GpuFlexCrossLineFields, gpu_fields,
};
use crate::compute::research_gpu::{GpuLab, bind_group_entry, f32s_to_bytes, storage_entry};
use std::vec::Vec;

const WORKGROUP_SIZE: u32 = 64;
const MAX_WORKGROUP_ITEMS: usize = 256;
const PARALLEL_MIN_ITEMS: usize = 96;
const LINE_STRIDE: usize = 14;
const ITEM_OUT_STRIDE: usize = 3;

const SERIAL_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> item_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> line_output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<f32>;

fn clamp_opt(value: f32, has_min: f32, min_value: f32, has_max: f32, max_value: f32) -> f32 {
    var result = value;
    if (has_max > 0.5) {
        result = min(result, max_value);
    }
    if (has_min > 0.5) {
        result = max(result, min_value);
    }
    return result;
}

fn solve_line(line_index: u32) {
    let lb = line_index * 14u;
    let start = u32(lines[lb]);
    let count = u32(lines[lb + 1u]);
    let line_known = lines[lb + 2u];
    let wrap = lines[lb + 3u];
    let is_row = lines[lb + 4u];
    let node_cross = lines[lb + 5u];
    let has_min_cross = lines[lb + 6u];
    let min_cross = lines[lb + 7u];
    let has_max_cross = lines[lb + 8u];
    let max_cross = lines[lb + 9u];
    let padding_border = lines[lb + 10u];
    let participant_count = lines[lb + 11u];

    var max_baseline = 0.0;
    let baselines_active = is_row > 0.5 && participant_count > 1.5;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let ib = (start + i) * 16u;
        let skip = items[ib] > 0.5;
        let may_measure = items[ib + 1u] > 0.5;
        let definite_inner = items[ib + 2u];
        let measured = items[ib + 3u];
        let has_tmin = items[ib + 4u];
        let tmin = items[ib + 5u];
        let has_tmax = items[ib + 6u];
        let tmax = items[ib + 7u];
        let pbs = items[ib + 8u];
        let margin_cross = items[ib + 9u];
        let initial_inner = items[ib + 10u];
        let initial_outer = items[ib + 11u];
        let participates = items[ib + 12u];
        let baseline_measure = items[ib + 13u];
        let margin_top = items[ib + 14u];

        var inner = definite_inner;
        var outer = initial_outer;
        if (skip) {
            inner = initial_inner;
            outer = initial_outer;
        } else if (may_measure) {
            inner = max(clamp_opt(measured, has_tmin, tmin, has_tmax, tmax), pbs);
            outer = inner + margin_cross;
        } else {
            outer = inner + margin_cross;
        }
        let baseline = select(0.0, baseline_measure + margin_top, baselines_active && participates > 0.5);
        max_baseline = max(max_baseline, baseline);
        let ob = (start + i) * 3u;
        item_output[ob] = inner;
        item_output[ob + 1u] = outer;
        item_output[ob + 2u] = baseline;
    }

    var cross_size = 0.0;
    if (line_known > 0.5) {
        cross_size = clamp_opt(node_cross, has_min_cross, min_cross, has_max_cross, max_cross);
        cross_size = max(cross_size - padding_border, 0.0);
    } else {
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let ib = (start + i) * 16u;
            let outer = item_output[(start + i) * 3u + 1u];
            let baseline = item_output[(start + i) * 3u + 2u];
            let participates = items[ib + 12u] > 0.5;
            let contribution = select(outer, max_baseline - baseline + outer, participates);
            cross_size = max(cross_size, contribution);
        }
        if (wrap < 0.5) {
            let min_bound = min_cross - padding_border;
            let max_bound = max_cross - padding_border;
            cross_size = clamp_opt(cross_size, has_min_cross, min_bound, has_max_cross, max_bound);
        }
    }
    line_output[line_index] = cross_size;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let line_index = global_id.x + u32(params[1]);
    if (line_index >= u32(params[0])) {
        return;
    }
    solve_line(line_index);
}
"#;

const WORKGROUP_SHADER: &str = r#"
const WORKGROUP_LANES: u32 = 64u;
const MAX_ITEMS: u32 = 256u;
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> item_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> line_output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<f32>;

var<workgroup> inner_shared: array<f32, 256>;
var<workgroup> outer_shared: array<f32, 256>;
var<workgroup> baseline_shared: array<f32, 256>;
var<workgroup> reduce_baseline: array<f32, 64>;
var<workgroup> reduce_cross: array<f32, 64>;
var<workgroup> cross_shared: f32;

fn clamp_opt(value: f32, has_min: f32, min_value: f32, has_max: f32, max_value: f32) -> f32 {
    var result = value;
    if (has_max > 0.5) {
        result = min(result, max_value);
    }
    if (has_min > 0.5) {
        result = max(result, min_value);
    }
    return result;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let line_index = workgroup_id.x;
    if (line_index >= u32(params[1])) {
        return;
    }
    let lane = local_id.x;
    let lb = line_index * 14u;
    let start = u32(lines[lb]);
    let count = u32(lines[lb + 1u]);
    let line_known = lines[lb + 2u];
    let wrap = lines[lb + 3u];
    let is_row = lines[lb + 4u];
    let node_cross = lines[lb + 5u];
    let has_min_cross = lines[lb + 6u];
    let min_cross = lines[lb + 7u];
    let has_max_cross = lines[lb + 8u];
    let max_cross = lines[lb + 9u];
    let padding_border = lines[lb + 10u];
    let participant_count = lines[lb + 11u];
    let baselines_active = is_row > 0.5 && participant_count > 1.5;

    // Phase 1: per-item hypothetical cross sizes and baselines.
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        let ib = (start + i) * 16u;
        let skip = items[ib] > 0.5;
        let may_measure = items[ib + 1u] > 0.5;
        let definite_inner = items[ib + 2u];
        let measured = items[ib + 3u];
        let has_tmin = items[ib + 4u];
        let tmin = items[ib + 5u];
        let has_tmax = items[ib + 6u];
        let tmax = items[ib + 7u];
        let pbs = items[ib + 8u];
        let margin_cross = items[ib + 9u];
        let initial_inner = items[ib + 10u];
        let initial_outer = items[ib + 11u];
        let participates = items[ib + 12u];
        let baseline_measure = items[ib + 13u];
        let margin_top = items[ib + 14u];

        var inner = definite_inner;
        var outer = initial_outer;
        if (skip) {
            inner = initial_inner;
            outer = initial_outer;
        } else if (may_measure) {
            inner = max(clamp_opt(measured, has_tmin, tmin, has_tmax, tmax), pbs);
            outer = inner + margin_cross;
        } else {
            outer = inner + margin_cross;
        }
        let baseline = select(0.0, baseline_measure + margin_top, baselines_active && participates > 0.5);
        inner_shared[i] = inner;
        outer_shared[i] = outer;
        baseline_shared[i] = baseline;
    }
    workgroupBarrier();

    // Phase 2: reduce max baseline.
    var local_baseline = 0.0;
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        local_baseline = max(local_baseline, baseline_shared[i]);
    }
    reduce_baseline[lane] = local_baseline;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            reduce_baseline[lane] = max(reduce_baseline[lane], reduce_baseline[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let max_baseline = reduce_baseline[0];

    // Phase 3: reduce max line cross contribution.
    var local_cross = 0.0;
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        let ib = (start + i) * 16u;
        let participates = items[ib + 12u] > 0.5;
        let outer = outer_shared[i];
        let baseline = baseline_shared[i];
        let contribution = select(outer, max_baseline - baseline + outer, participates);
        local_cross = max(local_cross, contribution);
    }
    reduce_cross[lane] = local_cross;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            reduce_cross[lane] = max(reduce_cross[lane], reduce_cross[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u) {
        var cross_size = reduce_cross[0];
        if (line_known > 0.5) {
            cross_size = clamp_opt(node_cross, has_min_cross, min_cross, has_max_cross, max_cross);
            cross_size = max(cross_size - padding_border, 0.0);
        } else if (wrap < 0.5) {
            let min_bound = min_cross - padding_border;
            let max_bound = max_cross - padding_border;
            cross_size = clamp_opt(cross_size, has_min_cross, min_bound, has_max_cross, max_bound);
        }
        cross_shared = cross_size;
    }
    workgroupBarrier();

    // Phase 4: publish line cross size and item outputs. Lane 1 writes the
    // line output so the publish barrier makes lane 0's cross value visible.
    if (lane == 1u) {
        line_output[line_index] = cross_shared;
    }
    for (var i: u32 = lane; i < count; i = i + WORKGROUP_LANES) {
        let ob = (start + i) * 3u;
        item_output[ob] = inner_shared[i];
        item_output[ob + 1u] = outer_shared[i];
        item_output[ob + 2u] = baseline_shared[i];
    }
}
"#;

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFlexCrossKernel {
    /// Choose workgroup-per-line for 96..=256 item lines, serial otherwise.
    Auto,
    /// One invocation per line.
    SerialPerLine,
    /// One workgroup per line with parallel item evaluation and max reductions.
    WorkgroupPerLine,
}

/// A wgpu device and pipelines that solve batches of prepared flex cross-size
/// containers.
pub struct GpuFlexCrossSolver {
    lab: GpuLab,
    pipeline: wgpu::ComputePipeline,
    parallel_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) struct FlexCrossPipelines {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) parallel_pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) fn create_flex_cross_pipelines(device: &wgpu::Device) -> FlexCrossPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flex_cross_research_gpu_bind_group_layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, true),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flex_cross_research_gpu_pipeline_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = create_pipeline(device, &pipeline_layout, "flex_cross_research_gpu_serial", SERIAL_SHADER);
    let parallel_pipeline =
        create_pipeline(device, &pipeline_layout, "flex_cross_research_gpu_workgroup", WORKGROUP_SHADER);
    FlexCrossPipelines { pipeline, parallel_pipeline, bind_group_layout }
}

impl GpuFlexCrossSolver {
    /// Create a headless wgpu device and the cross-size pipelines.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new("flex_cross_research_gpu")?;
        let FlexCrossPipelines { pipeline, parallel_pipeline, bind_group_layout } =
            create_flex_cross_pipelines(&lab.device);
        Ok(Self { lab, pipeline, parallel_pipeline, bind_group_layout })
    }

    /// Solve every supported container; unsupported containers return `None`.
    pub fn solve_batch(&self, inputs: &[FlexCrossContainerInput]) -> Vec<Option<FlexCrossOutput>> {
        self.solve_batch_impl(inputs, false, GpuFlexCrossKernel::Auto).0
    }

    /// Solve every supported container and report GPU compute-pass time in ns.
    pub fn solve_batch_timed(&self, inputs: &[FlexCrossContainerInput]) -> (Vec<Option<FlexCrossOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuFlexCrossKernel::Auto)
    }

    /// Solve every supported container with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[FlexCrossContainerInput],
        kernel: GpuFlexCrossKernel,
    ) -> (Vec<Option<FlexCrossOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    fn solve_batch_impl(
        &self,
        inputs: &[FlexCrossContainerInput],
        measure_timestamps: bool,
        kernel: GpuFlexCrossKernel,
    ) -> (Vec<Option<FlexCrossOutput>>, Option<f64>) {
        struct SourceLine {
            line_offset: usize,
            line: GpuFlexCrossLineFields,
            items: Vec<GpuFlexCrossItemFields>,
        }

        let measure_timestamps = measure_timestamps && self.lab.has_timestamps();
        let mut results: Vec<Option<FlexCrossOutput>> = vec![None; inputs.len()];
        let mut source_lines: Vec<SourceLine> = Vec::new();
        let mut container_sources: Vec<Vec<usize>> = vec![Vec::new(); inputs.len()];
        for (input_index, input) in inputs.iter().enumerate() {
            let Some((line_fields, item_fields)) = gpu_fields(input) else {
                continue;
            };
            let mut item_cursor = 0usize;
            for (line_offset, (line_field, line)) in line_fields.into_iter().zip(input.lines.iter()).enumerate() {
                let count = line.items.len();
                let items = item_fields[item_cursor..item_cursor + count].to_vec();
                item_cursor += count;
                let source_index = source_lines.len();
                source_lines.push(SourceLine { line_offset, line: line_field, items });
                container_sources[input_index].push(source_index);
            }
        }
        if source_lines.is_empty() {
            return (results, None);
        }

        let mut workgroup_lines = Vec::new();
        let mut serial_lines = Vec::new();
        for (index, line) in source_lines.iter().enumerate() {
            let count = line.items.len();
            let can_workgroup = count <= MAX_WORKGROUP_ITEMS;
            let use_workgroup = match kernel {
                GpuFlexCrossKernel::Auto => {
                    can_workgroup && count >= PARALLEL_MIN_ITEMS && count <= MAX_WORKGROUP_ITEMS
                }
                GpuFlexCrossKernel::SerialPerLine => false,
                GpuFlexCrossKernel::WorkgroupPerLine => can_workgroup,
            };
            if use_workgroup {
                workgroup_lines.push(index);
            } else {
                serial_lines.push(index);
            }
        }
        let workgroup_count = workgroup_lines.len();
        let packed_order: Vec<usize> = workgroup_lines.into_iter().chain(serial_lines).collect();
        let mut packed_of_source = vec![0usize; source_lines.len()];
        let mut packed_item_start = vec![0usize; source_lines.len()];

        let mut item_data: Vec<f32> = Vec::new();
        let mut line_data: Vec<f32> = Vec::with_capacity(packed_order.len() * LINE_STRIDE);
        let mut next_item_start = 0usize;
        for (line_index, &source_index) in packed_order.iter().enumerate() {
            let source = &source_lines[source_index];
            packed_of_source[source_index] = line_index;
            packed_item_start[source_index] = next_item_start;
            let count = source.items.len();
            line_data.extend_from_slice(&[
                next_item_start as f32,
                count as f32,
                source.line.line_known_cross,
                source.line.wrap,
                source.line.is_row,
                source.line.node_cross,
                source.line.has_min_cross,
                source.line.min_cross,
                source.line.has_max_cross,
                source.line.max_cross,
                source.line.padding_border_cross,
                source.line.participant_count,
                source.line._pad0,
                source.line._pad1,
            ]);
            for field in &source.items {
                item_data.extend_from_slice(&[
                    field.skip,
                    field.may_measure,
                    field.definite_inner,
                    field.measured_cross,
                    field.has_tmin,
                    field.tmin,
                    field.has_tmax,
                    field.tmax,
                    field.padding_border_cross,
                    field.margin_cross,
                    field.initial_inner_cross,
                    field.initial_outer_cross,
                    field.participates,
                    field.baseline_measure,
                    field.margin_top,
                    field._pad,
                ]);
            }
            next_item_start += count;
        }

        let line_count = packed_order.len();
        let total_items = next_item_start;
        let params_data = vec![line_count as f32, workgroup_count as f32, 0.0, 0.0];
        let item_out_bytes_len = total_items * ITEM_OUT_STRIDE * std::mem::size_of::<f32>();
        let line_out_bytes_len = line_count * std::mem::size_of::<f32>();

        let item_bytes = f32s_to_bytes(&item_data);
        let line_bytes = f32s_to_bytes(&line_data);
        let params_bytes = f32s_to_bytes(&params_data);
        let items_buffer = self.lab.create_storage_buffer("flex_cross_items", &item_bytes, wgpu::BufferUsages::STORAGE);
        let lines_buffer = self.lab.create_storage_buffer("flex_cross_lines", &line_bytes, wgpu::BufferUsages::STORAGE);
        let item_output_buffer = self.lab.create_storage_buffer(
            "flex_cross_item_output",
            &vec![0u8; item_out_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let line_output_buffer = self.lab.create_storage_buffer(
            "flex_cross_line_output",
            &vec![0u8; line_out_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffer =
            self.lab.create_storage_buffer("flex_cross_params", &params_bytes, wgpu::BufferUsages::STORAGE);
        let bind_group = self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flex_cross_research_gpu_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                bind_group_entry(0, &items_buffer),
                bind_group_entry(1, &lines_buffer),
                bind_group_entry(2, &item_output_buffer),
                bind_group_entry(3, &line_output_buffer),
                bind_group_entry(4, &params_buffer),
            ],
        });

        let mut encoder = self
            .lab
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flex_cross_research_gpu_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes(measure_timestamps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flex_cross_research_gpu_pass"),
                timestamp_writes,
            });
            if workgroup_count > 0 {
                pass.set_pipeline(&self.parallel_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroup_count as u32, 1, 1);
            }
            let serial_count = line_count - workgroup_count;
            if serial_count > 0 {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((serial_count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        let staging_buffer = self.lab.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flex_cross_readback"),
            size: (item_out_bytes_len + line_out_bytes_len) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&item_output_buffer, 0, &staging_buffer, 0, item_out_bytes_len as u64);
        encoder.copy_buffer_to_buffer(
            &line_output_buffer,
            0,
            &staging_buffer,
            item_out_bytes_len as u64,
            line_out_bytes_len as u64,
        );
        let timestamp_readback = self.lab.encode_timestamp_resolve(&mut encoder, measure_timestamps);
        self.lab.queue.submit([encoder.finish()]);

        let output_receiver = GpuLab::request_map(&staging_buffer);
        let timestamp_receiver = timestamp_readback.as_ref().map(GpuLab::request_map);
        let mapped = self.lab.map_f32_buffer(&staging_buffer, item_out_bytes_len + line_out_bytes_len, output_receiver);
        let gpu_nanoseconds = timestamp_readback.as_ref().and_then(|readback_buffer| {
            let receiver = timestamp_receiver?;
            self.lab.read_timestamps(readback_buffer, receiver)
        });
        let line_floats = item_out_bytes_len / std::mem::size_of::<f32>();

        for (input_index, input) in inputs.iter().enumerate() {
            let source_indices = &container_sources[input_index];
            if source_indices.is_empty() {
                continue;
            }
            let mut output_lines = Vec::with_capacity(source_indices.len());
            for &source_index in source_indices {
                let source = &source_lines[source_index];
                let packed_line = packed_of_source[source_index];
                let start = packed_item_start[source_index];
                let count = source.items.len();
                let original_line = &input.lines[source.line_offset];
                let mut items = Vec::with_capacity(count);
                for (offset, original_item) in original_line.items.iter().enumerate() {
                    let base = (start + offset) * ITEM_OUT_STRIDE;
                    let baseline = mapped[base + 2];
                    let mut hypothetical_inner = original_item.hypothetical_inner_size;
                    let mut hypothetical_outer = original_item.hypothetical_outer_size;
                    if input.dir.is_row() {
                        hypothetical_inner.height = mapped[base];
                        hypothetical_outer.height = mapped[base + 1];
                    } else {
                        hypothetical_inner.width = mapped[base];
                        hypothetical_outer.width = mapped[base + 1];
                    }
                    items.push(FlexCrossItemOutput { hypothetical_inner, hypothetical_outer, baseline });
                }
                output_lines.push(FlexCrossLineOutput { items, cross_size: mapped[line_floats + packed_line] });
            }
            results[input_index] = Some(FlexCrossOutput { lines: output_lines });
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
