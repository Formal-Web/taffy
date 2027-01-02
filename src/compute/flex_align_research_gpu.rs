//! wgpu batch candidate for CSS Flexbox §9.5/§9.6 main-axis free-space
//! distribution and cross-axis alignment on prepared line/item state. Lines
//! are flattened into item/line buffers and solved either with one invocation
//! per line or one workgroup per line with parallel item reductions and updates.
#![allow(clippy::missing_docs_in_private_items)]

use crate::compute::flex_align_research::{
    FlexAlignContainerInput, FlexAlignItemOutput, FlexAlignLineOutput, FlexAlignOutput, GpuFlexAlignItemFields,
    GpuFlexAlignLineFields, gpu_fields,
};
use crate::compute::research_gpu::{GpuLab, bind_group_entry, f32s_to_bytes, storage_entry};
use crate::geometry::Rect;
use std::vec::Vec;

const WORKGROUP_SIZE: u32 = 64;
const MAX_WORKGROUP_ITEMS: usize = 256;
const PARALLEL_MIN_ITEMS: usize = 64;
const LINE_STRIDE: usize = 20;
const ITEM_OUT_STRIDE: usize = 6;

const SHADER_COMMON: &str = r#"
fn sum_axis_gaps(gap: f32, n: f32) -> f32 {
    if (n <= 1.0) { return 0.0; }
    return gap * (n - 1.0);
}

fn bool_xor(a: bool, b: bool) -> bool {
    return (a && !b) || (!a && b);
}

fn apply_fallback(free: f32, n: f32, kw_in: u32, safe_in: bool) -> u32 {
    var kw = kw_in;
    var is_safe = safe_in;
    if (n <= 1.0 || free <= 0.0) {
        if (kw == 5u) {
            kw = 1u;
        } else if (kw == 6u) {
            kw = 1u;
            is_safe = true;
        } else if (kw == 7u || kw == 8u) {
            kw = 4u;
            is_safe = true;
        }
    }
    if (free <= 0.0 && is_safe) {
        kw = 0u;
    }
    return kw;
}

fn alignment_offset(free: f32, n: f32, gap: f32, mode: u32, reversed: bool, is_first: bool) -> f32 {
    if (is_first) {
        if (mode == 0u) {
            return 0.0;
        } else if (mode == 1u) {
            return select(0.0, free, reversed);
        } else if (mode == 2u) {
            return free;
        } else if (mode == 3u) {
            return select(free, 0.0, reversed);
        } else if (mode == 4u) {
            return free / 2.0;
        } else if (mode == 7u) {
            if (free >= 0.0) { return (free / n) / 2.0; } else { return free / 2.0; }
        } else if (mode == 8u) {
            if (free >= 0.0) { return free / (n + 1.0); } else { return free / 2.0; }
        }
        return 0.0;
    }
    let positive = max(free, 0.0);
    var extra = 0.0;
    if (mode == 6u) {
        extra = positive / (n - 1.0);
    } else if (mode == 7u) {
        extra = positive / n;
    } else if (mode == 8u) {
        extra = positive / (n + 1.0);
    }
    return gap + extra;
}

fn align_cross(
    free: f32,
    outer_cross: f32,
    baseline: f32,
    key_in: u32,
    safe: bool,
    max_baseline: f32,
    max_bottom: f32,
    is_row: bool,
    wrap_reverse: bool,
    is_column: bool,
    layout_rtl: bool,
    is_wrap: bool,
) -> f32 {
    let cross_rev = is_column && layout_rtl;
    var key = key_in;
    if (safe && free < 0.0) {
        key = 0u;
    }
    if (key == 0u) {
        return select(0.0, free, cross_rev);
    } else if (key == 1u) {
        return select(0.0, free, bool_xor(wrap_reverse, cross_rev));
    } else if (key == 2u) {
        return select(free, 0.0, cross_rev);
    } else if (key == 3u) {
        return select(free, 0.0, bool_xor(wrap_reverse, cross_rev));
    } else if (key == 4u) {
        return free / 2.0;
    } else if (key == 5u) {
        if (is_row) {
            if (wrap_reverse) {
                let line_cross = free + outer_cross;
                return line_cross - max_bottom - baseline;
            }
            return max_baseline - baseline;
        }
        let baseline_col_rev = cross_rev && !is_wrap;
        return select(0.0, free, bool_xor(wrap_reverse, baseline_col_rev));
    } else if (key == 6u) {
        return select(0.0, free, bool_xor(wrap_reverse, cross_rev));
    }
    return 0.0;
}
"#;

const SERIAL_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> item_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> line_output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<f32>;
"#;

const WORKGROUP_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> items: array<f32>;
@group(0) @binding(1) var<storage, read> lines: array<f32>;
@group(0) @binding(2) var<storage, read_write> item_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> line_output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<f32>;

var<workgroup> partial_outer: array<f32, 64>;
var<workgroup> partial_auto: array<f32, 64>;
var<workgroup> partial_max_base: array<f32, 64>;
var<workgroup> partial_max_bottom: array<f32, 64>;
var<workgroup> shared_free: f32;
var<workgroup> shared_margin: f32;
var<workgroup> shared_active: f32;
var<workgroup> shared_justify_mode: f32;
var<workgroup> shared_max_base: f32;
var<workgroup> shared_max_bottom: f32;
"#;

fn serial_shader() -> String {
    format!(
        "{SHADER_COMMON}{SERIAL_SHADER}{}",
        r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let line_index = global_id.x + u32(params[1]);
    if (line_index >= u32(params[0])) {
        return;
    }
    let lb = line_index * 20u;
    let start = u32(lines[lb]);
    let count = u32(lines[lb + 1u]);
    let n = f32(count);
    let cross_size = lines[lb + 2u];
    let total_line_cross = lines[lb + 3u];
    let inner_main = lines[lb + 4u];
    let inner_cross = lines[lb + 5u];
    let gap_main = lines[lb + 6u];
    let gap_cross = lines[lb + 7u];
    let is_row = lines[lb + 8u] > 0.5;
    let dir_reverse = lines[lb + 9u] > 0.5;
    let is_column = lines[lb + 10u] > 0.5;
    let wrap_reverse = lines[lb + 11u] > 0.5;
    let is_wrap = lines[lb + 12u] > 0.5;
    let layout_rtl = lines[lb + 13u] > 0.5;
    let justify_kw = u32(lines[lb + 14u]);
    let justify_safe = lines[lb + 15u] > 0.5;
    let align_kw = u32(lines[lb + 16u]);
    let align_safe = lines[lb + 17u] > 0.5;
    let line_index_in_container = lines[lb + 18u];
    let num_lines_in_container = lines[lb + 19u];

    var used = sum_axis_gaps(gap_main, n);
    var num_auto = 0.0;
    var max_baseline = 0.0;
    var max_bottom = 0.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let ib = (start + i) * 16u;
        used = used + items[ib];
        let auto_left = items[ib + 6u] > 0.5;
        let auto_right = items[ib + 7u] > 0.5;
        let auto_top = items[ib + 8u] > 0.5;
        let auto_bottom = items[ib + 9u] > 0.5;
        if (is_row) {
            if (auto_left) { num_auto = num_auto + 1.0; }
            if (auto_right) { num_auto = num_auto + 1.0; }
        } else {
            if (auto_top) { num_auto = num_auto + 1.0; }
            if (auto_bottom) { num_auto = num_auto + 1.0; }
        }
        let baseline = items[ib + 11u];
        max_baseline = max(max_baseline, baseline);
        let baseline_default = items[ib + 14u] > 0.5;
        let cross_auto = select(auto_left || auto_right, auto_top || auto_bottom, is_row);
        if (baseline_default && !cross_auto) {
            max_bottom = max(max_bottom, items[ib + 1u] - baseline);
        }
    }
    var free_main = inner_main - used;
    let main_active = free_main > 0.0 && num_auto > 0.0;
    var main_margin = 0.0;
    if (main_active) {
        main_margin = free_main / num_auto;
        free_main = 0.0;
    }
    let justify_mode = apply_fallback(free_main, n, justify_kw, justify_safe);

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let ib = (start + i) * 16u;
        let outer_cross = items[ib + 1u];
        var left = items[ib + 2u];
        var right = items[ib + 3u];
        var top = items[ib + 4u];
        var bottom = items[ib + 5u];
        let auto_left = items[ib + 6u] > 0.5;
        let auto_right = items[ib + 7u] > 0.5;
        let auto_top = items[ib + 8u] > 0.5;
        let auto_bottom = items[ib + 9u] > 0.5;
        var offset_cross = items[ib + 10u];
        let baseline = items[ib + 11u];
        let align_key = u32(items[ib + 12u]);
        let align_safe = items[ib + 13u] > 0.5;
        if (main_active) {
            if (is_row) {
                if (auto_left) { left = main_margin; }
                if (auto_right) { right = main_margin; }
            } else {
                if (auto_top) { top = main_margin; }
                if (auto_bottom) { bottom = main_margin; }
            }
        }
        let is_first = select(i == 0u, i + 1u == count, dir_reverse);
        let offset_main = alignment_offset(free_main, n, gap_main, justify_mode, dir_reverse, is_first);

        let free_cross = cross_size - outer_cross;
        let cross_start_auto = select(auto_left, auto_top, is_row);
        let cross_end_auto = select(auto_right, auto_bottom, is_row);
        if (cross_start_auto && cross_end_auto) {
            let half = free_cross / 2.0;
            if (is_row) { top = half; bottom = half; } else { left = half; right = half; }
        } else if (cross_start_auto) {
            if (is_row) { top = free_cross; } else { left = free_cross; }
        } else if (cross_end_auto) {
            if (is_row) { bottom = free_cross; } else { right = free_cross; }
        } else {
            offset_cross = align_cross(
                free_cross, outer_cross, baseline, align_key, align_safe,
                max_baseline, max_bottom, is_row, wrap_reverse, is_column, layout_rtl, is_wrap,
            );
        }
        let ob = (start + i) * 6u;
        item_output[ob] = left;
        item_output[ob + 1u] = right;
        item_output[ob + 2u] = top;
        item_output[ob + 3u] = bottom;
        item_output[ob + 4u] = offset_main;
        item_output[ob + 5u] = offset_cross;
    }

    let total_gap = sum_axis_gaps(gap_cross, num_lines_in_container);
    let free_align = inner_cross - total_line_cross - total_gap;
    let align_mode = apply_fallback(free_align, num_lines_in_container, align_kw, align_safe);
    let is_first_line = select(
        line_index_in_container == 0.0,
        line_index_in_container + 1.0 == num_lines_in_container,
        wrap_reverse,
    );
    line_output[line_index] = alignment_offset(
        free_align, num_lines_in_container, gap_cross, align_mode, wrap_reverse, is_first_line,
    );
}
"#
    )
}

fn workgroup_shader() -> String {
    format!(
        "{SHADER_COMMON}{WORKGROUP_SHADER}{}",
        r#"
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
    let lb = line_index * 20u;
    let start = u32(lines[lb]);
    let count = u32(lines[lb + 1u]);
    let n = f32(count);
    let cross_size = lines[lb + 2u];
    let total_line_cross = lines[lb + 3u];
    let inner_main = lines[lb + 4u];
    let inner_cross = lines[lb + 5u];
    let gap_main = lines[lb + 6u];
    let gap_cross = lines[lb + 7u];
    let is_row = lines[lb + 8u] > 0.5;
    let dir_reverse = lines[lb + 9u] > 0.5;
    let is_column = lines[lb + 10u] > 0.5;
    let wrap_reverse = lines[lb + 11u] > 0.5;
    let is_wrap = lines[lb + 12u] > 0.5;
    let layout_rtl = lines[lb + 13u] > 0.5;
    let justify_kw = u32(lines[lb + 14u]);
    let justify_safe = lines[lb + 15u] > 0.5;
    let align_kw = u32(lines[lb + 16u]);
    let align_safe = lines[lb + 17u] > 0.5;
    let line_index_in_container = lines[lb + 18u];
    let num_lines_in_container = lines[lb + 19u];

    var local_outer = 0.0;
    var local_auto = 0.0;
    var local_max_base = 0.0;
    var local_max_bottom = 0.0;
    for (var i: u32 = lane; i < count; i = i + 64u) {
        let ib = (start + i) * 16u;
        local_outer = local_outer + items[ib];
        let auto_left = items[ib + 6u] > 0.5;
        let auto_right = items[ib + 7u] > 0.5;
        let auto_top = items[ib + 8u] > 0.5;
        let auto_bottom = items[ib + 9u] > 0.5;
        if (is_row) {
            if (auto_left) { local_auto = local_auto + 1.0; }
            if (auto_right) { local_auto = local_auto + 1.0; }
        } else {
            if (auto_top) { local_auto = local_auto + 1.0; }
            if (auto_bottom) { local_auto = local_auto + 1.0; }
        }
        let baseline = items[ib + 11u];
        local_max_base = max(local_max_base, baseline);
        let baseline_default = items[ib + 14u] > 0.5;
        let cross_auto = select(auto_left || auto_right, auto_top || auto_bottom, is_row);
        if (baseline_default && !cross_auto) {
            local_max_bottom = max(local_max_bottom, items[ib + 1u] - baseline);
        }
    }
    partial_outer[lane] = local_outer;
    partial_auto[lane] = local_auto;
    partial_max_base[lane] = local_max_base;
    partial_max_bottom[lane] = local_max_bottom;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            partial_outer[lane] = partial_outer[lane] + partial_outer[lane + stride];
            partial_auto[lane] = partial_auto[lane] + partial_auto[lane + stride];
            partial_max_base[lane] = max(partial_max_base[lane], partial_max_base[lane + stride]);
            partial_max_bottom[lane] = max(partial_max_bottom[lane], partial_max_bottom[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lane == 0u) {
        let used = sum_axis_gaps(gap_main, n) + partial_outer[0];
        var free_main = inner_main - used;
        let num_auto = partial_auto[0];
        let main_active = free_main > 0.0 && num_auto > 0.0;
        var main_margin = 0.0;
        if (main_active) {
            main_margin = free_main / num_auto;
            free_main = 0.0;
        }
        shared_free = free_main;
        shared_margin = main_margin;
        shared_active = select(0.0, 1.0, main_active);
        shared_justify_mode = f32(apply_fallback(free_main, n, justify_kw, justify_safe));
        shared_max_base = partial_max_base[0];
        shared_max_bottom = partial_max_bottom[0];
        let total_gap = sum_axis_gaps(gap_cross, num_lines_in_container);
        let free_align = inner_cross - total_line_cross - total_gap;
        let align_mode = apply_fallback(free_align, num_lines_in_container, align_kw, align_safe);
        let is_first_line = select(
            line_index_in_container == 0.0,
            line_index_in_container + 1.0 == num_lines_in_container,
            wrap_reverse,
        );
        line_output[line_index] = alignment_offset(
            free_align, num_lines_in_container, gap_cross, align_mode, wrap_reverse, is_first_line,
        );
    }
    workgroupBarrier();

    let free_main = shared_free;
    let main_margin = shared_margin;
    let main_active = shared_active > 0.5;
    let justify_mode = u32(shared_justify_mode);
    let max_baseline = shared_max_base;
    let max_bottom = shared_max_bottom;
    for (var i: u32 = lane; i < count; i = i + 64u) {
        let ib = (start + i) * 16u;
        let outer_cross = items[ib + 1u];
        var left = items[ib + 2u];
        var right = items[ib + 3u];
        var top = items[ib + 4u];
        var bottom = items[ib + 5u];
        let auto_left = items[ib + 6u] > 0.5;
        let auto_right = items[ib + 7u] > 0.5;
        let auto_top = items[ib + 8u] > 0.5;
        let auto_bottom = items[ib + 9u] > 0.5;
        var offset_cross = items[ib + 10u];
        let baseline = items[ib + 11u];
        let align_key = u32(items[ib + 12u]);
        let align_safe = items[ib + 13u] > 0.5;
        if (main_active) {
            if (is_row) {
                if (auto_left) { left = main_margin; }
                if (auto_right) { right = main_margin; }
            } else {
                if (auto_top) { top = main_margin; }
                if (auto_bottom) { bottom = main_margin; }
            }
        }
        let is_first = select(i == 0u, i + 1u == count, dir_reverse);
        let offset_main = alignment_offset(free_main, n, gap_main, justify_mode, dir_reverse, is_first);
        let free_cross = cross_size - outer_cross;
        let cross_start_auto = select(auto_left, auto_top, is_row);
        let cross_end_auto = select(auto_right, auto_bottom, is_row);
        if (cross_start_auto && cross_end_auto) {
            let half = free_cross / 2.0;
            if (is_row) { top = half; bottom = half; } else { left = half; right = half; }
        } else if (cross_start_auto) {
            if (is_row) { top = free_cross; } else { left = free_cross; }
        } else if (cross_end_auto) {
            if (is_row) { bottom = free_cross; } else { right = free_cross; }
        } else {
            offset_cross = align_cross(
                free_cross, outer_cross, baseline, align_key, align_safe,
                max_baseline, max_bottom, is_row, wrap_reverse, is_column, layout_rtl, is_wrap,
            );
        }
        let ob = (start + i) * 6u;
        item_output[ob] = left;
        item_output[ob + 1u] = right;
        item_output[ob + 2u] = top;
        item_output[ob + 3u] = bottom;
        item_output[ob + 4u] = offset_main;
        item_output[ob + 5u] = offset_cross;
    }
}
"#
    )
}

/// Which GPU solver kernel to dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFlexAlignKernel {
    /// Choose workgroup-per-line for 64..=256 item lines, serial otherwise.
    Auto,
    /// One invocation per line.
    SerialPerLine,
    /// One workgroup per line with parallel item reductions and updates.
    WorkgroupPerLine,
}

/// A wgpu device and pipelines that solve batches of prepared flex alignment inputs.
pub struct GpuFlexAlignSolver {
    lab: GpuLab,
    pipeline: wgpu::ComputePipeline,
    parallel_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) struct FlexAlignPipelines {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) parallel_pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(crate) fn create_flex_align_pipelines(device: &wgpu::Device) -> FlexAlignPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flex_align_research_gpu_bind_group_layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, true),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("flex_align_research_gpu_pipeline_layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let serial_source = serial_shader();
    let parallel_source = workgroup_shader();
    let pipeline = create_pipeline(device, &pipeline_layout, "flex_align_research_gpu_serial", &serial_source);
    let parallel_pipeline =
        create_pipeline(device, &pipeline_layout, "flex_align_research_gpu_workgroup", &parallel_source);
    FlexAlignPipelines { pipeline, parallel_pipeline, bind_group_layout }
}

impl GpuFlexAlignSolver {
    /// Create a headless wgpu device and the alignment pipelines.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new("flex_align_research_gpu")?;
        let FlexAlignPipelines { pipeline, parallel_pipeline, bind_group_layout } =
            create_flex_align_pipelines(&lab.device);
        Ok(Self { lab, pipeline, parallel_pipeline, bind_group_layout })
    }

    /// Solve every supported container; unsupported containers return `None`.
    pub fn solve_batch(&self, inputs: &[FlexAlignContainerInput]) -> Vec<Option<FlexAlignOutput>> {
        self.solve_batch_impl(inputs, false, GpuFlexAlignKernel::Auto).0
    }

    /// Solve every supported container and report GPU compute-pass time in ns.
    pub fn solve_batch_timed(&self, inputs: &[FlexAlignContainerInput]) -> (Vec<Option<FlexAlignOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, GpuFlexAlignKernel::Auto)
    }

    /// Solve every supported container with a selected kernel and report compute-pass time.
    pub fn solve_batch_timed_with_kernel(
        &self,
        inputs: &[FlexAlignContainerInput],
        kernel: GpuFlexAlignKernel,
    ) -> (Vec<Option<FlexAlignOutput>>, Option<f64>) {
        self.solve_batch_impl(inputs, true, kernel)
    }

    fn solve_batch_impl(
        &self,
        inputs: &[FlexAlignContainerInput],
        measure_timestamps: bool,
        kernel: GpuFlexAlignKernel,
    ) -> (Vec<Option<FlexAlignOutput>>, Option<f64>) {
        struct SourceLine {
            line_offset: usize,
            line: GpuFlexAlignLineFields,
            items: Vec<GpuFlexAlignItemFields>,
        }

        let measure_timestamps = measure_timestamps && self.lab.has_timestamps();
        let mut results: Vec<Option<FlexAlignOutput>> = vec![None; inputs.len()];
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
                GpuFlexAlignKernel::Auto => (PARALLEL_MIN_ITEMS..=MAX_WORKGROUP_ITEMS).contains(&count),
                GpuFlexAlignKernel::SerialPerLine => false,
                GpuFlexAlignKernel::WorkgroupPerLine => can_workgroup,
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
                source.line.cross_size,
                source.line.total_line_cross_size,
                source.line.inner_main,
                source.line.inner_cross,
                source.line.gap_main,
                source.line.gap_cross,
                source.line.is_row,
                source.line.dir_reverse,
                source.line.is_column,
                source.line.is_wrap_reverse,
                source.line.is_wrap,
                source.line.layout_rtl,
                source.line.justify_keyword,
                source.line.justify_safe,
                source.line.align_content_keyword,
                source.line.align_content_safe,
                source.line.line_index,
                source.line.num_lines,
            ]);
            for field in &source.items {
                item_data.extend_from_slice(&[
                    field.outer_main,
                    field.outer_cross,
                    field.margin_left,
                    field.margin_right,
                    field.margin_top,
                    field.margin_bottom,
                    field.auto_left,
                    field.auto_right,
                    field.auto_top,
                    field.auto_bottom,
                    field.offset_cross_initial,
                    field.baseline,
                    field.align_keyword,
                    field.align_safe,
                    field.baseline_default,
                    field._pad1,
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
        let items_buffer = self.lab.create_storage_buffer("flex_align_items", &item_bytes, wgpu::BufferUsages::STORAGE);
        let lines_buffer = self.lab.create_storage_buffer("flex_align_lines", &line_bytes, wgpu::BufferUsages::STORAGE);
        let item_output_buffer = self.lab.create_storage_buffer(
            "flex_align_item_output",
            &vec![0u8; item_out_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let line_output_buffer = self.lab.create_storage_buffer(
            "flex_align_line_output",
            &vec![0u8; line_out_bytes_len],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let params_buffer =
            self.lab.create_storage_buffer("flex_align_params", &params_bytes, wgpu::BufferUsages::STORAGE);
        let bind_group = self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flex_align_research_gpu_bind_group"),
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
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flex_align_research_gpu_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes(measure_timestamps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flex_align_research_gpu_pass"),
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
            label: Some("flex_align_readback"),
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
                let mut items = Vec::with_capacity(count);
                for offset in 0..count {
                    let base = (start + offset) * ITEM_OUT_STRIDE;
                    items.push(FlexAlignItemOutput {
                        margin: Rect {
                            left: mapped[base],
                            right: mapped[base + 1],
                            top: mapped[base + 2],
                            bottom: mapped[base + 3],
                        },
                        offset_main: mapped[base + 4],
                        offset_cross: mapped[base + 5],
                    });
                }
                let _ = source.line_offset;
                let _ = input.dir;
                output_lines.push(FlexAlignLineOutput { offset_cross: mapped[line_floats + packed_line], items });
            }
            results[input_index] = Some(FlexAlignOutput { lines: output_lines });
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
