//! Mixed two-subject GPU wave experiment over a shared storage-buffer arena.
//!
//! Captured flex flexible-length lines and grid flexible-track axes are packed
//! into one storage buffer with aligned sections. Two compute passes (flex wave
//! then grid wave) run in one command submission and read back through one
//! staging buffer, so transfer and submission costs are shared across subjects.

use crate::compute::flex_research_gpu::{FlexPipelines, create_flex_pipelines};
use crate::compute::flexbox::research::{FlexItemOutput, FlexLineInput, onepass_supported};
use crate::compute::grid::grid_fr_research::{GridFrAxisInput, research_supported};
use crate::compute::grid_fr_research_gpu::{GridFrPipelines, create_grid_fr_pipelines};
use crate::compute::research_gpu::{GpuLab, bind_group_entry_slice, f32s_to_bytes};
use std::vec::Vec;

const ARENA_ALIGN: usize = 256;
const FLEX_WORKGROUP_SIZE: u32 = 64;
const GRID_WORKGROUP_SIZE: u32 = 64;
const FLEX_PARALLEL_MIN_ITEMS: usize = 80;
const FLEX_PARALLEL_MAX_ITEMS: usize = 128;
const GRID_PARALLEL_MIN_TRACKS: usize = 128;

/// Compute-pass timings for the two dependency waves, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct MixedWaveTiming {
    /// Flex flexible-length wave compute time.
    pub flex_ns: Option<f64>,
    /// Grid flexible-track wave compute time.
    pub grid_ns: Option<f64>,
}

/// A shared-arena wgpu solver that dispatches flex and grid wave kernels.
pub struct MixedWaveSolver {
    lab: GpuLab,
    flex: FlexPipelines,
    grid: GridFrPipelines,
}

struct ArenaBuilder {
    bytes: Vec<u8>,
}

impl ArenaBuilder {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn add_section(&mut self, values: &[f32]) -> (usize, usize) {
        while self.bytes.len() % ARENA_ALIGN != 0 {
            self.bytes.push(0);
        }
        let offset = self.bytes.len();
        let size = (values.len() * std::mem::size_of::<f32>()).max(4);
        self.bytes.resize(offset + size, 0);
        let encoded = f32s_to_bytes(values);
        self.bytes[offset..offset + encoded.len()].copy_from_slice(&encoded);
        (offset, size)
    }

    fn add_zero_section(&mut self, float_count: usize) -> (usize, usize) {
        self.add_section(&vec![0.0; float_count.max(1)])
    }
}

impl MixedWaveSolver {
    /// Create a headless wgpu device and both subject pipeline sets.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new_with_timestamp_count("mixed_wave_gpu", 4)?;
        let flex = create_flex_pipelines(&lab.device);
        let grid = create_grid_fr_pipelines(&lab.device);
        Ok(Self { lab, flex, grid })
    }

    /// Solve captured flex lines and grid axes in one submission without timing.
    pub fn solve_wave(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>) {
        let (flex_outputs, grid_outputs, _) = self.solve_wave_impl(flex_inputs, grid_inputs, false);
        (flex_outputs, grid_outputs)
    }

    /// Solve both subjects in one submission and report per-wave compute times.
    pub fn solve_wave_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Option<MixedWaveTiming>) {
        self.solve_wave_impl(flex_inputs, grid_inputs, true)
    }

    fn solve_wave_impl(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        measure_timestamps: bool,
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Option<MixedWaveTiming>) {
        let mut flex_results: Vec<Option<Vec<FlexItemOutput>>> = vec![None; flex_inputs.len()];
        let mut grid_results: Vec<Option<Vec<f32>>> = vec![None; grid_inputs.len()];

        // Partition flex lines into workgroup (80..=128 items) then serial.
        let mut flex_wg_indices = Vec::new();
        let mut flex_serial_indices = Vec::new();
        for (index, input) in flex_inputs.iter().enumerate() {
            if !onepass_supported(input) {
                continue;
            }
            let item_count = input.items.len();
            if (FLEX_PARALLEL_MIN_ITEMS..=FLEX_PARALLEL_MAX_ITEMS).contains(&item_count) {
                flex_wg_indices.push(index);
            } else {
                flex_serial_indices.push(index);
            }
        }
        let flex_wg_count = flex_wg_indices.len();
        let flex_serial_count = flex_serial_indices.len();
        let flex_packed_indices: Vec<usize> = flex_wg_indices.into_iter().chain(flex_serial_indices).collect();

        // Partition grid axes into workgroup (>=128 tracks) then serial.
        let mut grid_wg_indices = Vec::new();
        let mut grid_serial_indices = Vec::new();
        for (index, input) in grid_inputs.iter().enumerate() {
            if !research_supported(input) {
                continue;
            }
            if input.tracks.len() >= GRID_PARALLEL_MIN_TRACKS {
                grid_wg_indices.push(index);
            } else {
                grid_serial_indices.push(index);
            }
        }
        let grid_wg_count = grid_wg_indices.len();
        let grid_serial_count = grid_serial_indices.len();
        let grid_packed_indices: Vec<usize> = grid_wg_indices.into_iter().chain(grid_serial_indices).collect();

        if flex_packed_indices.is_empty() && grid_packed_indices.is_empty() {
            return (flex_results, grid_results, None);
        }
        let measure_timestamps = measure_timestamps && self.lab.has_timestamps();

        // Pack flex lines.
        let mut flex_item_data = Vec::new();
        let mut flex_line_data = Vec::new();
        let mut flex_line_starts = Vec::with_capacity(flex_packed_indices.len());
        let mut total_flex_items = 0usize;
        let mut max_flex_items = 0usize;
        for &index in &flex_packed_indices {
            let line = &flex_inputs[index];
            let start = total_flex_items;
            max_flex_items = max_flex_items.max(line.items.len());
            for item in &line.items {
                flex_item_data.push(item.flex_basis);
                flex_item_data.push(item.flex_grow);
                flex_item_data.push(item.min_main);
                flex_item_data.push(item.max_main.unwrap_or(0.0));
                flex_item_data.push(if item.max_main.is_some() { 1.0 } else { 0.0 });
                flex_item_data.push(0.0);
                flex_item_data.push(0.0);
                flex_item_data.push(0.0);
                total_flex_items += 1;
            }
            flex_line_data.push(start as f32);
            flex_line_data.push(line.items.len() as f32);
            flex_line_data.push(line.inner_main_size.unwrap_or(0.0));
            flex_line_data.push(0.0);
            flex_line_starts.push((start, line.items.len()));
        }
        let flex_line_count = flex_packed_indices.len();
        let max_flex_events = max_flex_items * 2;
        let flex_params_data = vec![flex_line_count as f32, max_flex_events as f32, flex_wg_count as f32, 0.0];

        // Pack grid axes.
        let mut grid_track_data = Vec::new();
        let mut grid_axis_data = Vec::new();
        let mut grid_axis_starts = Vec::with_capacity(grid_packed_indices.len());
        let mut total_grid_tracks = 0usize;
        for &index in &grid_packed_indices {
            let axis = &grid_inputs[index];
            let start = total_grid_tracks;
            for track in &axis.tracks {
                grid_track_data.push(track.base_size);
                grid_track_data.push(track.flex_factor.unwrap_or(0.0));
                grid_track_data.push(if track.flex_factor.is_some() { 1.0 } else { 0.0 });
                grid_track_data.push(0.0);
                total_grid_tracks += 1;
            }
            grid_axis_data.push(start as f32);
            grid_axis_data.push(axis.tracks.len() as f32);
            grid_axis_data.push(axis.available_space);
            grid_axis_data.push(0.0);
            grid_axis_starts.push((start, axis.tracks.len()));
        }
        let grid_axis_count = grid_packed_indices.len();
        let grid_params_data = vec![grid_axis_count as f32, grid_wg_count as f32, 0.0, 0.0];

        // Build shared read-only input and read-write output arenas with each
        // section aligned to 256 bytes.
        let mut input_arena = ArenaBuilder::new();
        let (flex_items_off, flex_items_size) = input_arena.add_section(&flex_item_data);
        let (flex_lines_off, flex_lines_size) = input_arena.add_section(&flex_line_data);
        let (flex_params_off, flex_params_size) = input_arena.add_section(&flex_params_data);
        let (grid_tracks_off, grid_tracks_size) = input_arena.add_section(&grid_track_data);
        let (grid_axes_off, grid_axes_size) = input_arena.add_section(&grid_axis_data);
        let (grid_params_off, grid_params_size) = input_arena.add_section(&grid_params_data);

        let mut output_arena = ArenaBuilder::new();
        let flex_output_floats = total_flex_items * 2;
        let (flex_out_off, flex_out_size) = output_arena.add_zero_section(flex_output_floats);
        let flex_scratch_floats = flex_line_count * max_flex_events * 2;
        let (flex_scratch_off, flex_scratch_size) = output_arena.add_zero_section(flex_scratch_floats);
        let (grid_out_off, grid_out_size) = output_arena.add_zero_section(total_grid_tracks);

        let input_buffer =
            self.lab.create_storage_buffer("mixed_wave_input_arena", &input_arena.bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.lab.create_storage_buffer(
            "mixed_wave_output_arena",
            &output_arena.bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let flex_parallel_bind = (flex_wg_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_parallel_bind_group"),
                layout: &self.flex.parallel_bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_items_off, flex_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_lines_off, flex_lines_size),
                    bind_group_entry_slice(2, &output_buffer, flex_out_off, flex_out_size),
                    bind_group_entry_slice(3, &input_buffer, flex_params_off, flex_params_size),
                ],
            })
        });
        let flex_serial_bind = (flex_serial_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_serial_bind_group"),
                layout: &self.flex.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_items_off, flex_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_lines_off, flex_lines_size),
                    bind_group_entry_slice(2, &output_buffer, flex_out_off, flex_out_size),
                    bind_group_entry_slice(3, &output_buffer, flex_scratch_off, flex_scratch_size),
                    bind_group_entry_slice(4, &input_buffer, flex_params_off, flex_params_size),
                ],
            })
        });
        let grid_bind = (grid_axis_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_grid_bind_group"),
                layout: &self.grid.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, grid_tracks_off, grid_tracks_size),
                    bind_group_entry_slice(1, &input_buffer, grid_axes_off, grid_axes_size),
                    bind_group_entry_slice(2, &output_buffer, grid_out_off, grid_out_size),
                    bind_group_entry_slice(3, &input_buffer, grid_params_off, grid_params_size),
                ],
            })
        });

        let mut encoder = self
            .lab
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mixed_wave_encoder") });
        {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, 0);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_flex_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &flex_parallel_bind {
                pass.set_pipeline(&self.flex.parallel_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(flex_wg_count as u32, 1, 1);
            }
            if let Some(bind_group) = &flex_serial_bind {
                pass.set_pipeline(&self.flex.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups((flex_serial_count as u32).div_ceil(FLEX_WORKGROUP_SIZE), 1, 1);
            }
        }
        {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, 2);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_grid_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &grid_bind {
                if grid_wg_count > 0 {
                    pass.set_pipeline(&self.grid.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(grid_wg_count as u32, 1, 1);
                }
                if grid_serial_count > 0 {
                    pass.set_pipeline(&self.grid.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups((grid_serial_count as u32).div_ceil(GRID_WORKGROUP_SIZE), 1, 1);
                }
            }
        }

        let flex_out_bytes = total_flex_items * 2 * std::mem::size_of::<f32>();
        let grid_out_bytes = total_grid_tracks * std::mem::size_of::<f32>();
        let readback_bytes = (flex_out_bytes + grid_out_bytes).max(4);
        let staging_buffer = self.lab.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mixed_wave_readback"),
            size: readback_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if flex_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_out_off as u64,
                &staging_buffer,
                0,
                flex_out_bytes as u64,
            );
        }
        if grid_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                grid_out_off as u64,
                &staging_buffer,
                flex_out_bytes as u64,
                grid_out_bytes as u64,
            );
        }
        let timestamp_readback = self.lab.encode_timestamp_resolve_pairs(&mut encoder, measure_timestamps, 2);
        self.lab.queue.submit([encoder.finish()]);

        let output_receiver = GpuLab::request_map(&staging_buffer);
        let timestamp_receiver = timestamp_readback.as_ref().map(GpuLab::request_map);
        let mapped = self.lab.map_f32_buffer(&staging_buffer, readback_bytes, output_receiver);
        let timing = timestamp_readback.as_ref().and_then(|readback_buffer| {
            let receiver = timestamp_receiver?;
            let pairs = self.lab.read_timestamp_pairs(readback_buffer, receiver, 2)?;
            Some(MixedWaveTiming { flex_ns: pairs.first().copied(), grid_ns: pairs.get(1).copied() })
        });

        let flex_out_floats = flex_out_bytes / std::mem::size_of::<f32>();
        for (packed_index, &input_index) in flex_packed_indices.iter().enumerate() {
            let (start, count) = flex_line_starts[packed_index];
            let mut outputs = Vec::with_capacity(count);
            for offset in 0..count {
                let base = (start + offset) * 2;
                outputs.push(FlexItemOutput { target_main: mapped[base], outer_target_main: mapped[base + 1] });
            }
            flex_results[input_index] = Some(outputs);
        }
        for (packed_index, &input_index) in grid_packed_indices.iter().enumerate() {
            let (start, count) = grid_axis_starts[packed_index];
            grid_results[input_index] = Some(mapped[flex_out_floats + start..flex_out_floats + start + count].to_vec());
        }
        (flex_results, grid_results, timing)
    }
}
