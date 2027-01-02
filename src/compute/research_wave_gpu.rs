//! Mixed six-stage GPU wave experiment over a shared storage-buffer arena.
//!
//! Captured flex base-size containers, flex flexible-length lines, grid
//! maximize-tracks axes, grid flexible-track axes, grid stretch-auto-tracks
//! axes and grid track-alignment axes are packed into one storage buffer with
//! aligned sections. Ordered compute passes (flex base, flex flexible-length,
//! grid maximize, grid flexible-track, grid stretch, grid align) run in one
//! command submission and read back through one staging buffer, so transfer
//! and submission costs are shared.
#![allow(clippy::missing_docs_in_private_items, clippy::too_many_arguments, clippy::type_complexity)]

use crate::compute::flex_align_research::{
    FlexAlignContainerInput, FlexAlignItemOutput, FlexAlignLineOutput, FlexAlignOutput,
    gpu_fields as flex_align_gpu_fields,
};
use crate::compute::flex_align_research_gpu::{FlexAlignPipelines, create_flex_align_pipelines};
use crate::compute::flex_base_research::{
    FlexBaseContainerInput, FlexBaseItemOutput, fast_path_fields, research_supported as flex_base_supported,
};
use crate::compute::flex_base_research_gpu::{FlexBasePipelines, create_flex_base_pipelines};
use crate::compute::flex_cross_research::{
    FlexCrossContainerInput, FlexCrossItemOutput, FlexCrossLineOutput, FlexCrossOutput,
    gpu_fields as flex_cross_gpu_fields,
};
use crate::compute::flex_cross_research_gpu::{FlexCrossPipelines, create_flex_cross_pipelines};
use crate::compute::flex_lines_research::{
    FlexLinesContainerInput, FlexLinesOutput, gpu_fields as flex_lines_gpu_fields,
    research_supported as flex_lines_supported,
};
use crate::compute::flex_lines_research_gpu::{FlexLinesPipelines, create_flex_lines_pipelines};
use crate::compute::flex_research_gpu::{FlexPipelines, create_flex_pipelines};
use crate::compute::flexbox::research::{FlexItemOutput, FlexLineInput, onepass_supported};
use crate::compute::grid::grid_align_research::{
    GridAlignAxisInput, research_supported as align_supported, scalars_for_gpu as align_scalars,
};
use crate::compute::grid::grid_fr_research::{GridFrAxisInput, research_supported};
use crate::compute::grid::grid_maximise_research::{GridMaximiseAxisInput, research_supported as maximise_supported};
use crate::compute::grid::grid_stretch_research::{GridStretchAxisInput, research_supported as stretch_supported};
use crate::compute::grid_align_research_gpu::{GridAlignPipelines, create_grid_align_pipelines};
use crate::compute::grid_fr_research_gpu::{GridFrPipelines, create_grid_fr_pipelines};
use crate::compute::grid_maximise_research_gpu::{GridMaximisePipelines, create_grid_maximise_pipelines};
use crate::compute::grid_stretch_research_gpu::{GridStretchPipelines, create_grid_stretch_pipelines};
use crate::compute::research_gpu::{GpuLab, bind_group_entry_slice, f32s_to_bytes};
use crate::style::AvailableSpace;
use crate::util::sys::f32_min;
use std::vec::Vec;

const ARENA_ALIGN: usize = 256;
const FLEX_WORKGROUP_SIZE: u32 = 64;
const GRID_WORKGROUP_SIZE: u32 = 64;
const FLEX_PARALLEL_MIN_ITEMS: usize = 80;
const FLEX_PARALLEL_MAX_ITEMS: usize = 128;
const FLEX_LINES_WORKGROUP_SIZE: u32 = 64;
const FLEX_CROSS_WORKGROUP_SIZE: u32 = 64;
const FLEX_CROSS_PARALLEL_MIN_ITEMS: usize = 96;
const FLEX_CROSS_PARALLEL_MAX_ITEMS: usize = 256;
const FLEX_CROSS_LINE_STRIDE: usize = 14;
const FLEX_CROSS_ITEM_OUT_STRIDE: usize = 3;
const FLEX_ALIGN_WORKGROUP_SIZE: u32 = 64;
const FLEX_ALIGN_PARALLEL_MIN_ITEMS: usize = 64;
const FLEX_ALIGN_PARALLEL_MAX_ITEMS: usize = 256;
const FLEX_ALIGN_LINE_STRIDE: usize = 20;
const FLEX_ALIGN_ITEM_OUT_STRIDE: usize = 6;
const GRID_PARALLEL_MIN_TRACKS: usize = 128;
const GRID_MAXIMISE_PARALLEL_MIN_TRACKS: usize = 96;
const GRID_STRETCH_PARALLEL_MIN_TRACKS: usize = 96;
const GRID_ALIGN_PARALLEL_MIN_TRACKS: usize = 48;
const GRID_ALIGN_PARALLEL_MAX_TRACKS: usize = 64;

/// Compute-pass timings for the dependency waves, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct MixedWaveTiming {
    /// Flex base-size wave compute time.
    pub flex_base_ns: Option<f64>,
    /// Flex line-collection wave compute time.
    pub flex_lines_ns: Option<f64>,
    /// Flex cross-size wave compute time.
    pub flex_cross_ns: Option<f64>,
    /// Flex main-axis/cross-axis alignment wave compute time.
    pub flex_align_ns: Option<f64>,
    /// Flex flexible-length wave compute time.
    pub flex_ns: Option<f64>,
    /// Grid maximize-tracks wave compute time.
    pub grid_maximise_ns: Option<f64>,
    /// Grid flexible-track wave compute time.
    pub grid_ns: Option<f64>,
    /// Grid stretch-auto-tracks wave compute time.
    pub grid_stretch_ns: Option<f64>,
    /// Grid track-alignment wave compute time.
    pub grid_align_ns: Option<f64>,
}

/// A shared-arena wgpu solver that dispatches flex and grid wave kernels.
pub struct MixedWaveSolver {
    lab: GpuLab,
    flex_base: FlexBasePipelines,
    flex_lines: FlexLinesPipelines,
    flex_cross: FlexCrossPipelines,
    flex_align: FlexAlignPipelines,
    flex: FlexPipelines,
    grid: GridFrPipelines,
    grid_maximise: GridMaximisePipelines,
    grid_stretch: GridStretchPipelines,
    grid_align: GridAlignPipelines,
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
        let size = std::mem::size_of_val(values).max(4);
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
    /// Create a headless wgpu device and every subject pipeline set.
    pub fn new() -> Result<Self, String> {
        let lab = GpuLab::new_with_timestamp_count("mixed_wave_gpu", 18)?;
        let flex_base = create_flex_base_pipelines(&lab.device);
        let flex_lines = create_flex_lines_pipelines(&lab.device);
        let flex_cross = create_flex_cross_pipelines(&lab.device);
        let flex_align = create_flex_align_pipelines(&lab.device);
        let flex = create_flex_pipelines(&lab.device);
        let grid = create_grid_fr_pipelines(&lab.device);
        let grid_maximise = create_grid_maximise_pipelines(&lab.device);
        let grid_stretch = create_grid_stretch_pipelines(&lab.device);
        let grid_align = create_grid_align_pipelines(&lab.device);
        Ok(Self {
            lab,
            flex_base,
            flex_lines,
            flex_cross,
            flex_align,
            flex,
            grid,
            grid_maximise,
            grid_stretch,
            grid_align,
        })
    }

    /// Solve captured flex lines and grid axes in one submission without timing.
    pub fn solve_wave(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>) {
        let (flex_outputs, grid_outputs, _, _, _, _, _, _) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, &[], &[], &[], false);
        (flex_outputs, grid_outputs)
    }

    /// Solve both subjects in one submission and report per-wave compute times.
    pub fn solve_wave_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Option<MixedWaveTiming>) {
        let (flex_outputs, grid_outputs, _, _, _, _, _, timing) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, &[], &[], &[], true);
        (flex_outputs, grid_outputs, timing)
    }

    /// Solve flex lines, grid maximize-tracks axes and grid flexible-track axes
    /// in one ordered submission without timing.
    pub fn solve_wave_with_maximise(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Vec<Option<Vec<f32>>>) {
        let (flex_outputs, grid_outputs, maximise_outputs, _, _, _, _, _) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, maximise_inputs, &[], &[], false);
        (flex_outputs, grid_outputs, maximise_outputs)
    }

    /// Solve all three stages in one submission and report per-wave compute times.
    pub fn solve_wave_with_maximise_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Vec<Option<Vec<f32>>>, Option<MixedWaveTiming>) {
        let (flex_outputs, grid_outputs, maximise_outputs, _, _, _, _, timing) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, maximise_inputs, &[], &[], true);
        (flex_outputs, grid_outputs, maximise_outputs, timing)
    }

    /// Solve all four stages in one ordered submission without timing.
    pub fn solve_wave_with_stretch(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
    ) -> (Vec<Option<Vec<FlexItemOutput>>>, Vec<Option<Vec<f32>>>, Vec<Option<Vec<f32>>>, Vec<Option<Vec<f32>>>) {
        let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, _, _, _, _) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, maximise_inputs, stretch_inputs, &[], false);
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs)
    }

    /// Solve all four stages in one submission and report per-wave compute times.
    pub fn solve_wave_with_stretch_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Option<MixedWaveTiming>,
    ) {
        let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, _, _, _, timing) =
            self.solve_wave_impl(&[], &[], flex_inputs, grid_inputs, maximise_inputs, stretch_inputs, &[], true);
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, timing)
    }

    /// Solve all five stages in one ordered submission without timing.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_base(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
    ) {
        let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, _, _, _) = self
            .solve_wave_impl(
                flex_base_inputs,
                &[],
                flex_inputs,
                grid_inputs,
                maximise_inputs,
                stretch_inputs,
                &[],
                false,
            );
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs)
    }

    /// Solve all five stages in one submission and report per-wave compute times.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_base_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Option<MixedWaveTiming>,
    ) {
        let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, _, _, timing) = self
            .solve_wave_impl(
                flex_base_inputs,
                &[],
                flex_inputs,
                grid_inputs,
                maximise_inputs,
                stretch_inputs,
                &[],
                true,
            );
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, timing)
    }

    /// Solve all six stages in one ordered submission without timing.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_align(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
    ) {
        let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, align_outputs, _, _) =
            self.solve_wave_impl(
                flex_base_inputs,
                &[],
                flex_inputs,
                grid_inputs,
                maximise_inputs,
                stretch_inputs,
                align_inputs,
                false,
            );
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, align_outputs)
    }

    /// Solve all six stages in one submission and report per-wave compute times.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_align_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Option<MixedWaveTiming>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            _,
            timing,
        ) = self.solve_wave_impl(
            flex_base_inputs,
            &[],
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            true,
        );
        (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, flex_base_outputs, align_outputs, timing)
    }

    /// Solve all seven stages in one ordered submission without timing.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_lines(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            _,
        ) = self.solve_wave_impl(
            flex_base_inputs,
            flex_lines_inputs,
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            false,
        );
        (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
        )
    }

    /// Solve all seven stages in one submission and report per-wave compute times.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_lines_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Option<MixedWaveTiming>,
    ) {
        self.solve_wave_impl(
            flex_base_inputs,
            flex_lines_inputs,
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            true,
        )
    }

    /// Solve all eight stages in one ordered submission without timing.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_cross(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_cross_inputs: &[FlexCrossContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Vec<Option<FlexCrossOutput>>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
            _,
            _,
        ) = self.solve_wave_impl_full(
            flex_base_inputs,
            flex_lines_inputs,
            flex_cross_inputs,
            &[],
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            false,
        );
        (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
        )
    }

    /// Solve all eight stages in one submission and report per-wave compute times.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_cross_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_cross_inputs: &[FlexCrossContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Vec<Option<FlexCrossOutput>>,
        Option<MixedWaveTiming>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
            _,
            timing,
        ) = self.solve_wave_impl_full(
            flex_base_inputs,
            flex_lines_inputs,
            flex_cross_inputs,
            &[],
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            true,
        );
        (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
            timing,
        )
    }

    /// Solve all nine stages in one ordered submission without timing.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_flex_align(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_cross_inputs: &[FlexCrossContainerInput],
        flex_align_inputs: &[FlexAlignContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Vec<Option<FlexCrossOutput>>,
        Vec<Option<FlexAlignOutput>>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
            flex_align_outputs,
            _,
        ) = self.solve_wave_impl_full(
            flex_base_inputs,
            flex_lines_inputs,
            flex_cross_inputs,
            flex_align_inputs,
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            false,
        );
        (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            flex_cross_outputs,
            flex_align_outputs,
        )
    }

    /// Solve all nine stages in one submission and report per-wave compute times.
    #[allow(clippy::type_complexity)]
    pub fn solve_wave_with_flex_align_timed(
        &self,
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        flex_base_inputs: &[FlexBaseContainerInput],
        align_inputs: &[GridAlignAxisInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_cross_inputs: &[FlexCrossContainerInput],
        flex_align_inputs: &[FlexAlignContainerInput],
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Vec<Option<FlexCrossOutput>>,
        Vec<Option<FlexAlignOutput>>,
        Option<MixedWaveTiming>,
    ) {
        self.solve_wave_impl_full(
            flex_base_inputs,
            flex_lines_inputs,
            flex_cross_inputs,
            flex_align_inputs,
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            true,
        )
    }

    #[allow(clippy::type_complexity)]
    fn solve_wave_impl(
        &self,
        flex_base_inputs: &[FlexBaseContainerInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        align_inputs: &[GridAlignAxisInput],
        measure_timestamps: bool,
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Option<MixedWaveTiming>,
    ) {
        let (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            _,
            _,
            timing,
        ) = self.solve_wave_impl_full(
            flex_base_inputs,
            flex_lines_inputs,
            &[],
            &[],
            flex_inputs,
            grid_inputs,
            maximise_inputs,
            stretch_inputs,
            align_inputs,
            measure_timestamps,
        );
        (
            flex_outputs,
            grid_outputs,
            maximise_outputs,
            stretch_outputs,
            flex_base_outputs,
            align_outputs,
            flex_lines_outputs,
            timing,
        )
    }

    #[allow(clippy::type_complexity)]
    fn solve_wave_impl_full(
        &self,
        flex_base_inputs: &[FlexBaseContainerInput],
        flex_lines_inputs: &[FlexLinesContainerInput],
        flex_cross_inputs: &[FlexCrossContainerInput],
        flex_align_inputs: &[FlexAlignContainerInput],
        flex_inputs: &[FlexLineInput],
        grid_inputs: &[GridFrAxisInput],
        maximise_inputs: &[GridMaximiseAxisInput],
        stretch_inputs: &[GridStretchAxisInput],
        align_inputs: &[GridAlignAxisInput],
        measure_timestamps: bool,
    ) -> (
        Vec<Option<Vec<FlexItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<Vec<FlexBaseItemOutput>>>,
        Vec<Option<Vec<f32>>>,
        Vec<Option<FlexLinesOutput>>,
        Vec<Option<FlexCrossOutput>>,
        Vec<Option<FlexAlignOutput>>,
        Option<MixedWaveTiming>,
    ) {
        let mut flex_results: Vec<Option<Vec<FlexItemOutput>>> = vec![None; flex_inputs.len()];
        let mut grid_results: Vec<Option<Vec<f32>>> = vec![None; grid_inputs.len()];
        let mut maximise_results: Vec<Option<Vec<f32>>> = vec![None; maximise_inputs.len()];
        let mut stretch_results: Vec<Option<Vec<f32>>> = vec![None; stretch_inputs.len()];
        let mut flex_base_results: Vec<Option<Vec<FlexBaseItemOutput>>> = vec![None; flex_base_inputs.len()];
        let mut align_results: Vec<Option<Vec<f32>>> = vec![None; align_inputs.len()];
        let mut flex_lines_results: Vec<Option<FlexLinesOutput>> = vec![None; flex_lines_inputs.len()];
        let mut flex_cross_results: Vec<Option<FlexCrossOutput>> = vec![None; flex_cross_inputs.len()];
        let mut flex_align_results: Vec<Option<FlexAlignOutput>> = vec![None; flex_align_inputs.len()];

        let flex_base_packed_indices: Vec<usize> = flex_base_inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| flex_base_supported(input))
            .map(|(index, _)| index)
            .collect();

        // The workgroup-per-container kernel measured slower at every size, so
        // flex line collection always uses the serial-per-container kernel.
        let flex_lines_wg_indices: Vec<usize> = Vec::new();
        let mut flex_lines_serial_indices = Vec::new();
        for (index, input) in flex_lines_inputs.iter().enumerate() {
            if !flex_lines_supported(input) {
                continue;
            }
            flex_lines_serial_indices.push(index);
        }
        let flex_lines_wg_count = flex_lines_wg_indices.len();
        let flex_lines_serial_count = flex_lines_serial_indices.len();
        let flex_lines_packed_indices: Vec<usize> =
            flex_lines_wg_indices.into_iter().chain(flex_lines_serial_indices).collect();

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

        // Partition maximize-tracks axes into workgroup (>=96 tracks) then serial.
        let mut maximise_wg_indices = Vec::new();
        let mut maximise_serial_indices = Vec::new();
        for (index, input) in maximise_inputs.iter().enumerate() {
            if !maximise_supported(input) {
                continue;
            }
            if input.tracks.len() >= GRID_MAXIMISE_PARALLEL_MIN_TRACKS {
                maximise_wg_indices.push(index);
            } else {
                maximise_serial_indices.push(index);
            }
        }
        let maximise_wg_count = maximise_wg_indices.len();
        let maximise_serial_count = maximise_serial_indices.len();
        let maximise_packed_indices: Vec<usize> =
            maximise_wg_indices.into_iter().chain(maximise_serial_indices).collect();

        // Partition stretch-auto-tracks axes into workgroup (>=96 tracks) then serial.
        let mut stretch_wg_indices = Vec::new();
        let mut stretch_serial_indices = Vec::new();
        for (index, input) in stretch_inputs.iter().enumerate() {
            if !stretch_supported(input) {
                continue;
            }
            if input.tracks.len() >= GRID_STRETCH_PARALLEL_MIN_TRACKS {
                stretch_wg_indices.push(index);
            } else {
                stretch_serial_indices.push(index);
            }
        }
        let stretch_wg_count = stretch_wg_indices.len();
        let stretch_serial_count = stretch_serial_indices.len();
        let stretch_packed_indices: Vec<usize> = stretch_wg_indices.into_iter().chain(stretch_serial_indices).collect();

        // Partition track-alignment axes into workgroup (48..=64 tracks) then serial.
        let mut align_wg_indices = Vec::new();
        let mut align_serial_indices = Vec::new();
        for (index, input) in align_inputs.iter().enumerate() {
            if !align_supported(input) {
                continue;
            }
            let track_count = input.tracks.len();
            if (GRID_ALIGN_PARALLEL_MIN_TRACKS..=GRID_ALIGN_PARALLEL_MAX_TRACKS).contains(&track_count) {
                align_wg_indices.push(index);
            } else {
                align_serial_indices.push(index);
            }
        }
        let align_wg_count = align_wg_indices.len();
        let align_serial_count = align_serial_indices.len();
        let align_packed_indices: Vec<usize> = align_wg_indices.into_iter().chain(align_serial_indices).collect();

        let has_flex_cross_inputs = flex_cross_inputs.iter().any(|input| flex_cross_gpu_fields(input).is_some());
        let has_flex_align_inputs = flex_align_inputs.iter().any(|input| flex_align_gpu_fields(input).is_some());
        if flex_packed_indices.is_empty()
            && grid_packed_indices.is_empty()
            && maximise_packed_indices.is_empty()
            && stretch_packed_indices.is_empty()
            && flex_base_packed_indices.is_empty()
            && align_packed_indices.is_empty()
            && flex_lines_packed_indices.is_empty()
            && !has_flex_cross_inputs
            && !has_flex_align_inputs
        {
            return (
                flex_results,
                grid_results,
                maximise_results,
                stretch_results,
                flex_base_results,
                align_results,
                flex_lines_results,
                flex_cross_results,
                flex_align_results,
                None,
            );
        }
        let measure_timestamps = measure_timestamps && self.lab.has_timestamps();

        // Pack flex base-size containers into a flattened item buffer.
        let mut flex_base_item_data = Vec::new();
        let mut flex_base_container_starts = Vec::with_capacity(flex_base_packed_indices.len());
        let mut total_flex_base_items = 0usize;
        for &index in &flex_base_packed_indices {
            let container = &flex_base_inputs[index];
            let start = total_flex_base_items;
            for item in &container.items {
                let fields = fast_path_fields(container, item).expect("supported container has supported items");
                flex_base_item_data.push(fields.basis);
                flex_base_item_data.push(fields.style_min_main);
                flex_base_item_data.push(fields.transferred_min_main.unwrap_or(0.0));
                match fields.transferred_max_main {
                    Some(max) => {
                        flex_base_item_data.push(max);
                        flex_base_item_data.push(1.0);
                    }
                    None => {
                        flex_base_item_data.push(0.0);
                        flex_base_item_data.push(0.0);
                    }
                }
                flex_base_item_data.push(fields.padding_border_sum);
                flex_base_item_data.push(fields.margin_main);
                flex_base_item_data.push(if fields.transferred_min_main.is_some() { 1.0 } else { 0.0 });
                total_flex_base_items += 1;
            }
            flex_base_container_starts.push((start, container.items.len()));
        }
        let flex_base_container_data: Vec<f32> = Vec::new();
        let flex_base_params_data = vec![total_flex_base_items as f32, 0.0];

        // Pack flex line-collection containers and their item outer main sizes.
        let mut flex_collect_item_data = Vec::new();
        let mut flex_collect_container_data = Vec::with_capacity(flex_lines_packed_indices.len() * 8);
        let mut flex_collect_starts = Vec::with_capacity(flex_lines_packed_indices.len());
        let mut total_flex_collect_items = 0usize;
        for &index in &flex_lines_packed_indices {
            let container = &flex_lines_inputs[index];
            let fields = flex_lines_gpu_fields(container).expect("supported container has line-break fields");
            let start = total_flex_collect_items;
            let count = container.item_hypothetical_outer_main.len();
            flex_collect_item_data.extend_from_slice(&container.item_hypothetical_outer_main);
            total_flex_collect_items += count;
            flex_collect_container_data.push(start as f32);
            flex_collect_container_data.push(count as f32);
            flex_collect_container_data.push(fields.mode_code);
            flex_collect_container_data.push(fields.limit);
            flex_collect_container_data.push(fields.gap);
            flex_collect_container_data.push(0.0);
            flex_collect_container_data.push(0.0);
            flex_collect_container_data.push(0.0);
            flex_collect_starts.push((start, count));
        }
        let flex_collect_container_count = flex_lines_packed_indices.len();
        let flex_collect_params_data = vec![flex_collect_container_count as f32, flex_lines_wg_count as f32, 0.0, 0.0];

        // Pack flex cross-size containers into flattened line/item buffers.
        struct FlexCrossSourceLine {
            line_offset: usize,
            line: crate::compute::flex_cross_research::GpuFlexCrossLineFields,
            items: Vec<crate::compute::flex_cross_research::GpuFlexCrossItemFields>,
        }
        let mut flex_cross_sources: Vec<FlexCrossSourceLine> = Vec::new();
        let mut flex_cross_container_sources: Vec<Vec<usize>> = vec![Vec::new(); flex_cross_inputs.len()];
        for (input_index, input) in flex_cross_inputs.iter().enumerate() {
            let Some((line_fields, item_fields)) = flex_cross_gpu_fields(input) else {
                continue;
            };
            let mut item_cursor = 0usize;
            for (line_offset, (line_field, line)) in line_fields.into_iter().zip(input.lines.iter()).enumerate() {
                let count = line.items.len();
                let items = item_fields[item_cursor..item_cursor + count].to_vec();
                item_cursor += count;
                let source_index = flex_cross_sources.len();
                flex_cross_sources.push(FlexCrossSourceLine { line_offset, line: line_field, items });
                flex_cross_container_sources[input_index].push(source_index);
            }
        }
        let mut flex_cross_wg_lines = Vec::new();
        let mut flex_cross_serial_lines = Vec::new();
        for (index, line) in flex_cross_sources.iter().enumerate() {
            let count = line.items.len();
            if (FLEX_CROSS_PARALLEL_MIN_ITEMS..=FLEX_CROSS_PARALLEL_MAX_ITEMS).contains(&count) {
                flex_cross_wg_lines.push(index);
            } else {
                flex_cross_serial_lines.push(index);
            }
        }
        let flex_cross_wg_count = flex_cross_wg_lines.len();
        let flex_cross_serial_count = flex_cross_serial_lines.len();
        let flex_cross_order: Vec<usize> = flex_cross_wg_lines.into_iter().chain(flex_cross_serial_lines).collect();
        let mut flex_cross_packed_of_source = vec![0usize; flex_cross_sources.len()];
        let mut flex_cross_item_start = vec![0usize; flex_cross_sources.len()];
        let mut flex_cross_item_data: Vec<f32> = Vec::new();
        let mut flex_cross_line_data: Vec<f32> = Vec::with_capacity(flex_cross_order.len() * FLEX_CROSS_LINE_STRIDE);
        let mut total_flex_cross_items = 0usize;
        for (line_index, &source_index) in flex_cross_order.iter().enumerate() {
            let source = &flex_cross_sources[source_index];
            let count = source.items.len();
            flex_cross_packed_of_source[source_index] = line_index;
            flex_cross_item_start[source_index] = total_flex_cross_items;
            flex_cross_line_data.extend_from_slice(&[
                total_flex_cross_items as f32,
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
                flex_cross_item_data.extend_from_slice(&[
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
            total_flex_cross_items += count;
        }
        let flex_cross_line_count = flex_cross_order.len();
        let flex_cross_params_data = vec![flex_cross_line_count as f32, flex_cross_wg_count as f32, 0.0, 0.0];

        // Pack flex alignment containers into flattened line/item buffers.
        struct FlexAlignSourceLine {
            line: crate::compute::flex_align_research::GpuFlexAlignLineFields,
            items: Vec<crate::compute::flex_align_research::GpuFlexAlignItemFields>,
        }
        let mut flex_align_sources: Vec<FlexAlignSourceLine> = Vec::new();
        let mut flex_align_container_sources: Vec<Vec<usize>> = vec![Vec::new(); flex_align_inputs.len()];
        for (input_index, input) in flex_align_inputs.iter().enumerate() {
            let Some((line_fields, item_fields)) = flex_align_gpu_fields(input) else {
                continue;
            };
            let mut item_cursor = 0usize;
            for (line_field, line) in line_fields.into_iter().zip(input.lines.iter()) {
                let count = line.items.len();
                let items = item_fields[item_cursor..item_cursor + count].to_vec();
                item_cursor += count;
                let source_index = flex_align_sources.len();
                flex_align_sources.push(FlexAlignSourceLine { line: line_field, items });
                flex_align_container_sources[input_index].push(source_index);
            }
        }
        let mut flex_align_wg_lines = Vec::new();
        let mut flex_align_serial_lines = Vec::new();
        for (index, line) in flex_align_sources.iter().enumerate() {
            let count = line.items.len();
            if (FLEX_ALIGN_PARALLEL_MIN_ITEMS..=FLEX_ALIGN_PARALLEL_MAX_ITEMS).contains(&count) {
                flex_align_wg_lines.push(index);
            } else {
                flex_align_serial_lines.push(index);
            }
        }
        let flex_align_wg_count = flex_align_wg_lines.len();
        let flex_align_serial_count = flex_align_serial_lines.len();
        let flex_align_order: Vec<usize> = flex_align_wg_lines.into_iter().chain(flex_align_serial_lines).collect();
        let mut flex_align_packed_of_source = vec![0usize; flex_align_sources.len()];
        let mut flex_align_item_start = vec![0usize; flex_align_sources.len()];
        let mut flex_align_item_data: Vec<f32> = Vec::new();
        let mut flex_align_line_data: Vec<f32> = Vec::with_capacity(flex_align_order.len() * FLEX_ALIGN_LINE_STRIDE);
        let mut total_flex_align_items = 0usize;
        for (line_index, &source_index) in flex_align_order.iter().enumerate() {
            let source = &flex_align_sources[source_index];
            let count = source.items.len();
            flex_align_packed_of_source[source_index] = line_index;
            flex_align_item_start[source_index] = total_flex_align_items;
            flex_align_line_data.extend_from_slice(&[
                total_flex_align_items as f32,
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
                flex_align_item_data.extend_from_slice(&[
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
            total_flex_align_items += count;
        }
        let flex_align_line_count = flex_align_order.len();
        let flex_align_params_data = vec![flex_align_line_count as f32, flex_align_wg_count as f32, 0.0, 0.0];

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

        // Pack grid flexible-track axes.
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

        // Pack grid maximize-tracks axes.
        let mut maximise_track_data = Vec::new();
        let mut maximise_axis_data = Vec::new();
        let mut maximise_axis_starts = Vec::with_capacity(maximise_packed_indices.len());
        let mut total_maximise_tracks = 0usize;
        for &index in &maximise_packed_indices {
            let axis = &maximise_inputs[index];
            let AvailableSpace::Definite(available_space) = axis.available_space else {
                continue;
            };
            let start = total_maximise_tracks;
            for track in &axis.tracks {
                maximise_track_data.push(track.base_size);
                maximise_track_data.push(f32_min(track.growth_limit, track.fit_content_limit));
                maximise_track_data.push(0.0);
                maximise_track_data.push(0.0);
                total_maximise_tracks += 1;
            }
            maximise_axis_data.push(start as f32);
            maximise_axis_data.push(axis.tracks.len() as f32);
            maximise_axis_data.push(available_space);
            maximise_axis_data.push(0.0);
            maximise_axis_starts.push((start, axis.tracks.len()));
        }
        let maximise_axis_count = maximise_packed_indices.len();
        let maximise_params_data = vec![maximise_axis_count as f32, maximise_wg_count as f32];

        // Pack grid stretch-auto-tracks axes.
        let mut stretch_track_data = Vec::new();
        let mut stretch_axis_data = Vec::new();
        let mut stretch_axis_starts = Vec::with_capacity(stretch_packed_indices.len());
        let mut total_stretch_tracks = 0usize;
        for &index in &stretch_packed_indices {
            let axis = &stretch_inputs[index];
            let target = match axis.available_space {
                AvailableSpace::Definite(value) => value,
                _ => axis.min_size.expect("supported indefinite axis has a finite min size"),
            };
            let start = total_stretch_tracks;
            for track in &axis.tracks {
                stretch_track_data.push(track.base_size);
                stretch_track_data.push(if track.is_auto { 1.0 } else { 0.0 });
                stretch_track_data.push(0.0);
                stretch_track_data.push(0.0);
                total_stretch_tracks += 1;
            }
            stretch_axis_data.push(start as f32);
            stretch_axis_data.push(axis.tracks.len() as f32);
            stretch_axis_data.push(target);
            stretch_axis_data.push(0.0);
            stretch_axis_starts.push((start, axis.tracks.len()));
        }
        let stretch_axis_count = stretch_packed_indices.len();
        let stretch_params_data = vec![stretch_axis_count as f32, stretch_wg_count as f32];

        // Pack grid track-alignment axes.
        let mut align_track_data = Vec::new();
        let mut align_axis_data = Vec::new();
        let mut align_axis_starts = Vec::with_capacity(align_packed_indices.len());
        let mut total_align_tracks = 0usize;
        for &index in &align_packed_indices {
            let axis = &align_inputs[index];
            let scalars = align_scalars(axis).expect("supported axis has alignment scalars");
            let start = total_align_tracks;
            for track in &axis.tracks {
                align_track_data.push(track.base_size);
                align_track_data.push(if track.is_collapsed { 1.0 } else { 0.0 });
                align_track_data.push(0.0);
                align_track_data.push(0.0);
                total_align_tracks += 1;
            }
            align_axis_data.push(start as f32);
            align_axis_data.push(axis.tracks.len() as f32);
            align_axis_data.push(scalars.start_offset);
            align_axis_data.push(scalars.first_offset);
            align_axis_data.push(scalars.spacing);
            align_axis_data.push(if scalars.reversed { 1.0 } else { 0.0 });
            align_axis_data.push(0.0);
            align_axis_data.push(0.0);
            align_axis_starts.push((start, axis.tracks.len()));
        }
        let align_axis_count = align_packed_indices.len();
        let align_params_data = vec![align_axis_count as f32, align_wg_count as f32];

        // Build shared read-only input and read-write output arenas with each
        // section aligned to 256 bytes.
        let mut input_arena = ArenaBuilder::new();
        let (flex_base_items_off, flex_base_items_size) = input_arena.add_section(&flex_base_item_data);
        let (flex_base_containers_off, flex_base_containers_size) = input_arena.add_section(&flex_base_container_data);
        let (flex_base_params_off, flex_base_params_size) = input_arena.add_section(&flex_base_params_data);
        let (flex_collect_items_off, flex_collect_items_size) = input_arena.add_section(&flex_collect_item_data);
        let (flex_collect_containers_off, flex_collect_containers_size) =
            input_arena.add_section(&flex_collect_container_data);
        let (flex_collect_params_off, flex_collect_params_size) = input_arena.add_section(&flex_collect_params_data);
        let (flex_cross_items_off, flex_cross_items_size) = input_arena.add_section(&flex_cross_item_data);
        let (flex_cross_lines_off, flex_cross_lines_size) = input_arena.add_section(&flex_cross_line_data);
        let (flex_cross_params_off, flex_cross_params_size) = input_arena.add_section(&flex_cross_params_data);
        let (flex_align_items_off, flex_align_items_size) = input_arena.add_section(&flex_align_item_data);
        let (flex_align_lines_off, flex_align_lines_size) = input_arena.add_section(&flex_align_line_data);
        let (flex_align_params_off, flex_align_params_size) = input_arena.add_section(&flex_align_params_data);
        let (flex_items_off, flex_items_size) = input_arena.add_section(&flex_item_data);
        let (flex_lines_off, flex_lines_size) = input_arena.add_section(&flex_line_data);
        let (flex_params_off, flex_params_size) = input_arena.add_section(&flex_params_data);
        let (grid_tracks_off, grid_tracks_size) = input_arena.add_section(&grid_track_data);
        let (grid_axes_off, grid_axes_size) = input_arena.add_section(&grid_axis_data);
        let (grid_params_off, grid_params_size) = input_arena.add_section(&grid_params_data);
        let (maximise_tracks_off, maximise_tracks_size) = input_arena.add_section(&maximise_track_data);
        let (maximise_axes_off, maximise_axes_size) = input_arena.add_section(&maximise_axis_data);
        let (maximise_params_off, maximise_params_size) = input_arena.add_section(&maximise_params_data);
        let (stretch_tracks_off, stretch_tracks_size) = input_arena.add_section(&stretch_track_data);
        let (stretch_axes_off, stretch_axes_size) = input_arena.add_section(&stretch_axis_data);
        let (stretch_params_off, stretch_params_size) = input_arena.add_section(&stretch_params_data);
        let (align_tracks_off, align_tracks_size) = input_arena.add_section(&align_track_data);
        let (align_axes_off, align_axes_size) = input_arena.add_section(&align_axis_data);
        let (align_params_off, align_params_size) = input_arena.add_section(&align_params_data);

        let mut output_arena = ArenaBuilder::new();
        let flex_base_output_floats = total_flex_base_items * 5;
        let (flex_base_out_off, flex_base_out_size) = output_arena.add_zero_section(flex_base_output_floats);
        let flex_output_floats = total_flex_items * 2;
        let (flex_out_off, flex_out_size) = output_arena.add_zero_section(flex_output_floats);
        let flex_scratch_floats = flex_line_count * max_flex_events * 2;
        let (flex_scratch_off, flex_scratch_size) = output_arena.add_zero_section(flex_scratch_floats);
        let (grid_out_off, grid_out_size) = output_arena.add_zero_section(total_grid_tracks);
        let (maximise_out_off, maximise_out_size) = output_arena.add_zero_section(total_maximise_tracks);
        let (stretch_out_off, stretch_out_size) = output_arena.add_zero_section(total_stretch_tracks);
        let (align_out_off, align_out_size) = output_arena.add_zero_section(total_align_tracks);
        let (flex_collect_out_off, flex_collect_out_size) = output_arena.add_zero_section(total_flex_collect_items);
        let (flex_cross_item_out_off, flex_cross_item_out_size) =
            output_arena.add_zero_section(total_flex_cross_items * FLEX_CROSS_ITEM_OUT_STRIDE);
        let (flex_cross_line_out_off, flex_cross_line_out_size) = output_arena.add_zero_section(flex_cross_line_count);
        let (flex_align_item_out_off, flex_align_item_out_size) =
            output_arena.add_zero_section(total_flex_align_items * FLEX_ALIGN_ITEM_OUT_STRIDE);
        let (flex_align_line_out_off, flex_align_line_out_size) = output_arena.add_zero_section(flex_align_line_count);

        let input_buffer =
            self.lab.create_storage_buffer("mixed_wave_input_arena", &input_arena.bytes, wgpu::BufferUsages::STORAGE);
        let output_buffer = self.lab.create_storage_buffer(
            "mixed_wave_output_arena",
            &output_arena.bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let flex_base_bind = (!flex_base_packed_indices.is_empty()).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_base_bind_group"),
                layout: &self.flex_base.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_base_items_off, flex_base_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_base_containers_off, flex_base_containers_size),
                    bind_group_entry_slice(2, &output_buffer, flex_base_out_off, flex_base_out_size),
                    bind_group_entry_slice(3, &input_buffer, flex_base_params_off, flex_base_params_size),
                ],
            })
        });
        let flex_collect_bind = (!flex_lines_packed_indices.is_empty()).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_lines_bind_group"),
                layout: &self.flex_lines.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_collect_items_off, flex_collect_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_collect_containers_off, flex_collect_containers_size),
                    bind_group_entry_slice(2, &output_buffer, flex_collect_out_off, flex_collect_out_size),
                    bind_group_entry_slice(3, &input_buffer, flex_collect_params_off, flex_collect_params_size),
                ],
            })
        });
        let flex_cross_bind = (!flex_cross_sources.is_empty()).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_cross_bind_group"),
                layout: &self.flex_cross.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_cross_items_off, flex_cross_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_cross_lines_off, flex_cross_lines_size),
                    bind_group_entry_slice(2, &output_buffer, flex_cross_item_out_off, flex_cross_item_out_size),
                    bind_group_entry_slice(3, &output_buffer, flex_cross_line_out_off, flex_cross_line_out_size),
                    bind_group_entry_slice(4, &input_buffer, flex_cross_params_off, flex_cross_params_size),
                ],
            })
        });
        let flex_align_bind = (!flex_align_sources.is_empty()).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_flex_align_bind_group"),
                layout: &self.flex_align.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, flex_align_items_off, flex_align_items_size),
                    bind_group_entry_slice(1, &input_buffer, flex_align_lines_off, flex_align_lines_size),
                    bind_group_entry_slice(2, &output_buffer, flex_align_item_out_off, flex_align_item_out_size),
                    bind_group_entry_slice(3, &output_buffer, flex_align_line_out_off, flex_align_line_out_size),
                    bind_group_entry_slice(4, &input_buffer, flex_align_params_off, flex_align_params_size),
                ],
            })
        });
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
        let maximise_bind = (maximise_axis_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_grid_maximise_bind_group"),
                layout: &self.grid_maximise.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, maximise_tracks_off, maximise_tracks_size),
                    bind_group_entry_slice(1, &input_buffer, maximise_axes_off, maximise_axes_size),
                    bind_group_entry_slice(2, &output_buffer, maximise_out_off, maximise_out_size),
                    bind_group_entry_slice(3, &input_buffer, maximise_params_off, maximise_params_size),
                ],
            })
        });
        let stretch_bind = (stretch_axis_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_grid_stretch_bind_group"),
                layout: &self.grid_stretch.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, stretch_tracks_off, stretch_tracks_size),
                    bind_group_entry_slice(1, &input_buffer, stretch_axes_off, stretch_axes_size),
                    bind_group_entry_slice(2, &output_buffer, stretch_out_off, stretch_out_size),
                    bind_group_entry_slice(3, &input_buffer, stretch_params_off, stretch_params_size),
                ],
            })
        });

        let align_bind = (align_axis_count > 0).then(|| {
            self.lab.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mixed_wave_grid_align_bind_group"),
                layout: &self.grid_align.bind_group_layout,
                entries: &[
                    bind_group_entry_slice(0, &input_buffer, align_tracks_off, align_tracks_size),
                    bind_group_entry_slice(1, &input_buffer, align_axes_off, align_axes_size),
                    bind_group_entry_slice(2, &output_buffer, align_out_off, align_out_size),
                    bind_group_entry_slice(3, &input_buffer, align_params_off, align_params_size),
                ],
            })
        });

        let has_flex_base = !flex_base_packed_indices.is_empty();
        let has_flex_lines = !flex_lines_packed_indices.is_empty();
        let has_flex_cross = !flex_cross_sources.is_empty();
        let has_flex_align = !flex_align_sources.is_empty();
        let has_maximise = maximise_axis_count > 0;
        let has_stretch = stretch_axis_count > 0;
        let has_align = align_axis_count > 0;
        let mut query_index = 0u32;
        let flex_base_query = if has_flex_base {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let flex_lines_query = if has_flex_lines {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let flex_cross_query = if has_flex_cross {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let flex_query = query_index;
        query_index += 2;
        let flex_align_query = if has_flex_align {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let maximise_query = if has_maximise {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let grid_query = query_index;
        query_index += 2;
        let stretch_query = if has_stretch {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let align_query = if has_align {
            let index = query_index;
            query_index += 2;
            Some(index)
        } else {
            None
        };
        let timestamp_pairs: u32 = query_index / 2;
        let mut encoder = self
            .lab
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mixed_wave_encoder") });
        if let Some(flex_base_query) = flex_base_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, flex_base_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_flex_base_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &flex_base_bind {
                pass.set_pipeline(&self.flex_base.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups((total_flex_base_items as u32).div_ceil(FLEX_WORKGROUP_SIZE), 1, 1);
            }
        }
        if let Some(flex_lines_query) = flex_lines_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, flex_lines_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_flex_lines_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &flex_collect_bind {
                if flex_lines_wg_count > 0 {
                    pass.set_pipeline(&self.flex_lines.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(flex_lines_wg_count as u32, 1, 1);
                }
                if flex_lines_serial_count > 0 {
                    pass.set_pipeline(&self.flex_lines.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(
                        (flex_lines_serial_count as u32).div_ceil(FLEX_LINES_WORKGROUP_SIZE),
                        1,
                        1,
                    );
                }
            }
        }
        if let Some(flex_cross_query) = flex_cross_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, flex_cross_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_flex_cross_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &flex_cross_bind {
                if flex_cross_wg_count > 0 {
                    pass.set_pipeline(&self.flex_cross.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(flex_cross_wg_count as u32, 1, 1);
                }
                if flex_cross_serial_count > 0 {
                    pass.set_pipeline(&self.flex_cross.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(
                        (flex_cross_serial_count as u32).div_ceil(FLEX_CROSS_WORKGROUP_SIZE),
                        1,
                        1,
                    );
                }
            }
        }
        {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, flex_query);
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
        if let Some(flex_align_query) = flex_align_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, flex_align_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_flex_align_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &flex_align_bind {
                if flex_align_wg_count > 0 {
                    pass.set_pipeline(&self.flex_align.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(flex_align_wg_count as u32, 1, 1);
                }
                if flex_align_serial_count > 0 {
                    pass.set_pipeline(&self.flex_align.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(
                        (flex_align_serial_count as u32).div_ceil(FLEX_ALIGN_WORKGROUP_SIZE),
                        1,
                        1,
                    );
                }
            }
        }
        if let Some(maximise_query) = maximise_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, maximise_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_grid_maximise_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &maximise_bind {
                if maximise_wg_count > 0 {
                    pass.set_pipeline(&self.grid_maximise.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(maximise_wg_count as u32, 1, 1);
                }
                if maximise_serial_count > 0 {
                    pass.set_pipeline(&self.grid_maximise.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups((maximise_serial_count as u32).div_ceil(GRID_WORKGROUP_SIZE), 1, 1);
                }
            }
        }
        {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, grid_query);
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
        if let Some(stretch_query) = stretch_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, stretch_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_grid_stretch_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &stretch_bind {
                if stretch_wg_count > 0 {
                    pass.set_pipeline(&self.grid_stretch.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(stretch_wg_count as u32, 1, 1);
                }
                if stretch_serial_count > 0 {
                    pass.set_pipeline(&self.grid_stretch.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups((stretch_serial_count as u32).div_ceil(GRID_WORKGROUP_SIZE), 1, 1);
                }
            }
        }

        let flex_base_out_bytes = total_flex_base_items * 5 * std::mem::size_of::<f32>();
        if let Some(align_query) = align_query {
            let timestamp_writes = self.lab.timestamp_writes_pair(measure_timestamps, align_query);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mixed_wave_grid_align_pass"),
                timestamp_writes,
            });
            if let Some(bind_group) = &align_bind {
                if align_wg_count > 0 {
                    pass.set_pipeline(&self.grid_align.parallel_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(align_wg_count as u32, 1, 1);
                }
                if align_serial_count > 0 {
                    pass.set_pipeline(&self.grid_align.pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups((align_serial_count as u32).div_ceil(GRID_WORKGROUP_SIZE), 1, 1);
                }
            }
        }

        let flex_out_bytes = total_flex_items * 2 * std::mem::size_of::<f32>();
        let grid_out_bytes = total_grid_tracks * std::mem::size_of::<f32>();
        let maximise_out_bytes = total_maximise_tracks * std::mem::size_of::<f32>();
        let stretch_out_bytes = total_stretch_tracks * std::mem::size_of::<f32>();
        let align_out_bytes = total_align_tracks * std::mem::size_of::<f32>();
        let flex_collect_out_bytes = total_flex_collect_items * std::mem::size_of::<f32>();
        let flex_cross_item_out_bytes =
            total_flex_cross_items * FLEX_CROSS_ITEM_OUT_STRIDE * std::mem::size_of::<f32>();
        let flex_cross_line_out_bytes = flex_cross_line_count * std::mem::size_of::<f32>();
        let flex_cross_out_bytes = flex_cross_item_out_bytes + flex_cross_line_out_bytes;
        let flex_align_item_out_bytes =
            total_flex_align_items * FLEX_ALIGN_ITEM_OUT_STRIDE * std::mem::size_of::<f32>();
        let flex_align_line_out_bytes = flex_align_line_count * std::mem::size_of::<f32>();
        let flex_align_out_bytes = flex_align_item_out_bytes + flex_align_line_out_bytes;
        let readback_bytes = (flex_base_out_bytes
            + flex_out_bytes
            + grid_out_bytes
            + maximise_out_bytes
            + stretch_out_bytes
            + align_out_bytes
            + flex_collect_out_bytes
            + flex_cross_out_bytes
            + flex_align_out_bytes)
            .max(4);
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
        if maximise_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                maximise_out_off as u64,
                &staging_buffer,
                (flex_out_bytes + grid_out_bytes) as u64,
                maximise_out_bytes as u64,
            );
        }
        if stretch_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                stretch_out_off as u64,
                &staging_buffer,
                (flex_out_bytes + grid_out_bytes + maximise_out_bytes) as u64,
                stretch_out_bytes as u64,
            );
        }
        if flex_base_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_base_out_off as u64,
                &staging_buffer,
                (flex_out_bytes + grid_out_bytes + maximise_out_bytes + stretch_out_bytes) as u64,
                flex_base_out_bytes as u64,
            );
        }
        if align_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                align_out_off as u64,
                &staging_buffer,
                (flex_out_bytes + grid_out_bytes + maximise_out_bytes + stretch_out_bytes + flex_base_out_bytes) as u64,
                align_out_bytes as u64,
            );
        }
        if flex_collect_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_collect_out_off as u64,
                &staging_buffer,
                (flex_out_bytes
                    + grid_out_bytes
                    + maximise_out_bytes
                    + stretch_out_bytes
                    + flex_base_out_bytes
                    + align_out_bytes) as u64,
                flex_collect_out_bytes as u64,
            );
        }
        let cross_readback_base = flex_out_bytes
            + grid_out_bytes
            + maximise_out_bytes
            + stretch_out_bytes
            + flex_base_out_bytes
            + align_out_bytes
            + flex_collect_out_bytes;
        if flex_cross_item_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_cross_item_out_off as u64,
                &staging_buffer,
                cross_readback_base as u64,
                flex_cross_item_out_bytes as u64,
            );
        }
        if flex_cross_line_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_cross_line_out_off as u64,
                &staging_buffer,
                (cross_readback_base + flex_cross_item_out_bytes) as u64,
                flex_cross_line_out_bytes as u64,
            );
        }
        let align_readback_base = cross_readback_base + flex_cross_item_out_bytes + flex_cross_line_out_bytes;
        if flex_align_item_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_align_item_out_off as u64,
                &staging_buffer,
                align_readback_base as u64,
                flex_align_item_out_bytes as u64,
            );
        }
        if flex_align_line_out_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &output_buffer,
                flex_align_line_out_off as u64,
                &staging_buffer,
                (align_readback_base + flex_align_item_out_bytes) as u64,
                flex_align_line_out_bytes as u64,
            );
        }
        let timestamp_readback =
            self.lab.encode_timestamp_resolve_pairs(&mut encoder, measure_timestamps, timestamp_pairs);
        self.lab.queue.submit([encoder.finish()]);

        let output_receiver = GpuLab::request_map(&staging_buffer);
        let timestamp_receiver = timestamp_readback.as_ref().map(GpuLab::request_map);
        let mapped = self.lab.map_f32_buffer(&staging_buffer, readback_bytes, output_receiver);
        let timing = timestamp_readback.as_ref().and_then(|readback_buffer| {
            let receiver = timestamp_receiver?;
            let pairs = self.lab.read_timestamp_pairs(readback_buffer, receiver, timestamp_pairs)?;
            let mut cursor = 0usize;
            let mut timing = MixedWaveTiming::default();
            if has_flex_base {
                timing.flex_base_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            if has_flex_lines {
                timing.flex_lines_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            if has_flex_cross {
                timing.flex_cross_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            timing.flex_ns = pairs.get(cursor).copied();
            cursor += 1;
            if has_flex_align {
                timing.flex_align_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            if has_maximise {
                timing.grid_maximise_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            timing.grid_ns = pairs.get(cursor).copied();
            cursor += 1;
            if has_stretch {
                timing.grid_stretch_ns = pairs.get(cursor).copied();
                cursor += 1;
            }
            if has_align {
                timing.grid_align_ns = pairs.get(cursor).copied();
            }
            Some(timing)
        });

        let flex_out_floats = flex_out_bytes / std::mem::size_of::<f32>();
        let grid_out_floats = grid_out_bytes / std::mem::size_of::<f32>();
        let maximise_out_floats = maximise_out_bytes / std::mem::size_of::<f32>();
        let stretch_out_floats = stretch_out_bytes / std::mem::size_of::<f32>();
        let flex_base_out_floats = flex_base_out_bytes / std::mem::size_of::<f32>();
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
        for (packed_index, &input_index) in maximise_packed_indices.iter().enumerate() {
            let (start, count) = maximise_axis_starts[packed_index];
            let output_offset = flex_out_floats + grid_out_floats;
            maximise_results[input_index] = Some(mapped[output_offset + start..output_offset + start + count].to_vec());
        }
        for (packed_index, &input_index) in stretch_packed_indices.iter().enumerate() {
            let (start, count) = stretch_axis_starts[packed_index];
            let output_offset = flex_out_floats + grid_out_floats + maximise_out_floats;
            stretch_results[input_index] = Some(mapped[output_offset + start..output_offset + start + count].to_vec());
        }
        let flex_base_output_offset = flex_out_floats + grid_out_floats + maximise_out_floats + stretch_out_floats;
        for (packed_index, &input_index) in flex_base_packed_indices.iter().enumerate() {
            let (start, count) = flex_base_container_starts[packed_index];
            let mut outputs = Vec::with_capacity(count);
            for offset in 0..count {
                let base = flex_base_output_offset + (start + offset) * 5;
                outputs.push(FlexBaseItemOutput {
                    flex_basis: mapped[base],
                    inner_flex_basis: mapped[base + 1],
                    flex_basis_is_definite: true,
                    resolved_minimum_main_size: mapped[base + 2],
                    hypothetical_inner_main: mapped[base + 3],
                    hypothetical_outer_main: mapped[base + 4],
                });
            }
            flex_base_results[input_index] = Some(outputs);
        }
        let align_output_offset =
            flex_out_floats + grid_out_floats + maximise_out_floats + stretch_out_floats + flex_base_out_floats;
        for (packed_index, &input_index) in align_packed_indices.iter().enumerate() {
            let (start, count) = align_axis_starts[packed_index];
            align_results[input_index] =
                Some(mapped[align_output_offset + start..align_output_offset + start + count].to_vec());
        }
        let flex_collect_output_offset = flex_out_floats
            + grid_out_floats
            + maximise_out_floats
            + stretch_out_floats
            + flex_base_out_floats
            + (align_out_bytes / std::mem::size_of::<f32>());
        for (packed_index, &input_index) in flex_lines_packed_indices.iter().enumerate() {
            let (start, count) = flex_collect_starts[packed_index];
            let mut line_item_counts = Vec::new();
            let mut current = 0usize;
            for offset in 0..count {
                current += 1;
                if mapped[flex_collect_output_offset + start + offset] > 0.5 {
                    line_item_counts.push(current);
                    current = 0;
                }
            }
            if current > 0 {
                line_item_counts.push(current);
            }
            flex_lines_results[input_index] = Some(FlexLinesOutput { line_item_counts });
        }
        let cross_item_out_floats = flex_cross_item_out_bytes / std::mem::size_of::<f32>();
        let cross_line_out_floats = flex_cross_line_out_bytes / std::mem::size_of::<f32>();
        let cross_output_offset = flex_out_floats
            + grid_out_floats
            + maximise_out_floats
            + stretch_out_floats
            + flex_base_out_floats
            + (align_out_bytes / std::mem::size_of::<f32>())
            + (flex_collect_out_bytes / std::mem::size_of::<f32>());
        let cross_line_offset = cross_output_offset + cross_item_out_floats;
        for (input_index, input) in flex_cross_inputs.iter().enumerate() {
            let source_indices = &flex_cross_container_sources[input_index];
            if source_indices.is_empty() {
                continue;
            }
            let mut output_lines = Vec::with_capacity(source_indices.len());
            for &source_index in source_indices {
                let source = &flex_cross_sources[source_index];
                let packed_line = flex_cross_packed_of_source[source_index];
                let start = flex_cross_item_start[source_index];
                let count = source.items.len();
                let original_line = &input.lines[source.line_offset];
                let mut items = Vec::with_capacity(count);
                for (offset, original_item) in original_line.items.iter().enumerate() {
                    let base = cross_output_offset + (start + offset) * FLEX_CROSS_ITEM_OUT_STRIDE;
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
                output_lines.push(FlexCrossLineOutput { items, cross_size: mapped[cross_line_offset + packed_line] });
            }
            flex_cross_results[input_index] = Some(FlexCrossOutput { lines: output_lines });
        }
        let align_output_offset = align_readback_base / std::mem::size_of::<f32>();
        let align_item_out_floats = flex_align_item_out_bytes / std::mem::size_of::<f32>();
        for (input_index, _input) in flex_align_inputs.iter().enumerate() {
            let source_indices = &flex_align_container_sources[input_index];
            if source_indices.is_empty() {
                continue;
            }
            let mut output_lines: Vec<FlexAlignLineOutput> = Vec::with_capacity(source_indices.len());
            for &source_index in source_indices {
                let source = &flex_align_sources[source_index];
                let packed_line = flex_align_packed_of_source[source_index];
                let start = flex_align_item_start[source_index];
                let count = source.items.len();
                let mut items = Vec::with_capacity(count);
                for offset in 0..count {
                    let base = align_output_offset + (start + offset) * FLEX_ALIGN_ITEM_OUT_STRIDE;
                    items.push(FlexAlignItemOutput {
                        margin: crate::geometry::Rect {
                            left: mapped[base],
                            right: mapped[base + 1],
                            top: mapped[base + 2],
                            bottom: mapped[base + 3],
                        },
                        offset_main: mapped[base + 4],
                        offset_cross: mapped[base + 5],
                    });
                }
                output_lines.push(FlexAlignLineOutput {
                    offset_cross: mapped[align_output_offset + align_item_out_floats + packed_line],
                    items,
                });
            }
            flex_align_results[input_index] = Some(FlexAlignOutput { lines: output_lines });
        }
        let _ = cross_line_out_floats;
        (
            flex_results,
            grid_results,
            maximise_results,
            stretch_results,
            flex_base_results,
            align_results,
            flex_lines_results,
            flex_cross_results,
            flex_align_results,
            timing,
        )
    }
}
