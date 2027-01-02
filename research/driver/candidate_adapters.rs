//! Candidate adapters (agent-owned). Inputs, candidate preparation,
//! supported-domain and GPU hooks live here; stock adapters live in
//! `stock_adapters.rs`.

pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
    }
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        low + self.unit() * (high - low)
    }
    pub fn below(&mut self, limit: usize) -> usize {
        (self.next_u64() % limit.max(1) as u64) as usize
    }
}

#[allow(dead_code)]
pub fn distort_f32_values(values: &mut [f32]) {
    if let Some(first) = values.first_mut() {
        *first += 10.0;
    }
}

#[cfg(feature = "research-grid-maximise")]
pub mod grid_maximise {
    use super::{Rng, distort_f32_values};
    use crate::driver::CandidateAdapter;
    use taffy::compute::grid_maximise_research::{
        GridMaximiseAxisInput, GridMaximiseTrackInput, PreparedGridMaximiseBatch, research_supported,
    };
    use taffy::style::AvailableSpace;

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedGridMaximiseBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = GridMaximiseAxisInput;
        type Output = Vec<f32>;
        const NAME: &'static str = "grid-maximise";
        const MODEL_BOUNDS: &'static str = "3 tracks; base {0,2}, limit {0,2,4}, width {1,3,7}; scale 2520";
        const GPU_REQUIRED: bool = cfg!(feature = "research-grid-maximise-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95);
            let tracks = (0..size.max(1))
                .map(|_| {
                    let base = rng.range(0.0, 120.0);
                    let growth = base + rng.range(0.0, 300.0);
                    let fit = if rng.below(4) == 0 { f32::INFINITY } else { base + rng.range(0.0, 240.0) };
                    GridMaximiseTrackInput { base_size: base, growth_limit: growth, fit_content_limit: fit }
                })
                .collect::<Vec<_>>();
            let used: f32 = tracks.iter().map(|track| track.base_size).sum();
            GridMaximiseAxisInput { available_space: AvailableSpace::Definite(used + rng.range(0.0, 500.0)), tracks }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedGridMaximiseBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.tracks.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.iter().map(|value| *value as f64).collect()
        }
        fn distort(output: &mut Self::Output) {
            distort_f32_values(output);
        }

        fn model_inputs() -> Vec<Self::Input> {
            const U: f32 = 2520.0;
            let mut types = Vec::new();
            for base in [0.0f32, 2.0] {
                for limit in [0.0f32, 2.0, 4.0] {
                    if limit >= base {
                        types.push(GridMaximiseTrackInput {
                            base_size: base * U,
                            growth_limit: limit * U,
                            fit_content_limit: f32::INFINITY,
                        });
                        types.push(GridMaximiseTrackInput {
                            base_size: base * U,
                            growth_limit: limit * U,
                            fit_content_limit: limit * U,
                        });
                    }
                }
            }
            let types = &types[..types.len().min(4)];
            let mut inputs = Vec::new();
            for a in types {
                for b in types {
                    for c in types {
                        for width in [1.0f32, 3.0, 7.0] {
                            inputs.push(GridMaximiseAxisInput {
                                available_space: AvailableSpace::Definite(width * U),
                                tracks: vec![*a, *b, *c],
                            });
                        }
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::grid_maximise_research::start_capture();
            crate::fixtures::layout_fixtures(&["grid", "blockgrid", "gridflex"], 24, || {});
            taffy::compute::grid_maximise_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            vec![
                GridMaximiseAxisInput { available_space: AvailableSpace::Definite(100.0), tracks: Vec::new() },
                GridMaximiseAxisInput {
                    available_space: AvailableSpace::MinContent,
                    tracks: vec![GridMaximiseTrackInput {
                        base_size: 0.0,
                        growth_limit: 10.0,
                        fit_content_limit: f32::INFINITY,
                    }],
                },
            ]
        }

        fn reset_candidate_calls() {
            taffy::compute::grid_maximise_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::grid_maximise_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-grid-maximise-gpu")]
            {
                let solver = taffy::compute::grid_maximise_research_gpu::GpuGridMaximiseSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-grid-maximise-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-grid-fr")]
pub mod grid_fr {
    use super::{Rng, distort_f32_values};
    use crate::driver::CandidateAdapter;
    use taffy::compute::grid_fr_research::{GridFrAxisInput, GridFrTrackInput, PreparedGridBatch, research_supported};

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedGridBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = GridFrAxisInput;
        type Output = Vec<f32>;
        const NAME: &'static str = "grid-fr";
        const MODEL_BOUNDS: &'static str = "2 tracks; factor {1,2,3} or fixed; base {0,2}, width {1,3,7}; scale 2520";
        const GPU_REQUIRED: bool = cfg!(feature = "research-grid-fr-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 1);
            let tracks = (0..size.max(1))
                .map(|_| {
                    let base = rng.range(0.0, 120.0);
                    let flex =
                        if rng.below(3) == 0 { None } else { Some(1.0 + rng.below(4) as f32 + rng.range(0.0, 0.5)) };
                    GridFrTrackInput { base_size: base, flex_factor: flex }
                })
                .collect::<Vec<_>>();
            let used: f32 = tracks.iter().map(|track| track.base_size).sum();
            GridFrAxisInput { available_space: used + rng.range(50.0, 550.0), tracks }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedGridBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.tracks.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.iter().map(|value| *value as f64).collect()
        }
        fn distort(output: &mut Self::Output) {
            distort_f32_values(output);
        }

        fn model_inputs() -> Vec<Self::Input> {
            const U: f32 = 2520.0;
            let mut types = Vec::new();
            for base in [0.0f32, 2.0] {
                types.push(GridFrTrackInput { base_size: base * U, flex_factor: None });
                for factor in [1.0f32, 2.0, 3.0] {
                    types.push(GridFrTrackInput { base_size: base * U, flex_factor: Some(factor) });
                }
            }
            let mut inputs = Vec::new();
            for left in &types {
                for right in &types {
                    for width in [1.0f32, 3.0, 7.0] {
                        inputs.push(GridFrAxisInput { available_space: width * U, tracks: vec![*left, *right] });
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::grid_fr_research::start_capture();
            crate::fixtures::layout_fixtures(&["grid", "blockgrid", "gridflex"], 24, || {});
            taffy::compute::grid_fr_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            vec![
                GridFrAxisInput { available_space: 100.0, tracks: Vec::new() },
                GridFrAxisInput {
                    available_space: f32::INFINITY,
                    tracks: vec![GridFrTrackInput { base_size: 0.0, flex_factor: Some(1.0) }],
                },
            ]
        }

        fn reset_candidate_calls() {
            taffy::compute::grid_fr_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::grid_fr_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-grid-fr-gpu")]
            {
                let solver = taffy::compute::grid_fr_research_gpu::GpuGridFrSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-grid-fr-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-grid-stretch")]
pub mod grid_stretch {
    use super::{Rng, distort_f32_values};
    use crate::driver::CandidateAdapter;
    use taffy::compute::grid_stretch_research::{
        GridStretchAxisInput, GridStretchTrackInput, PreparedGridStretchBatch, research_supported,
    };
    use taffy::style::AvailableSpace;

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedGridStretchBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = GridStretchAxisInput;
        type Output = Vec<f32>;
        const NAME: &'static str = "grid-stretch";
        const MODEL_BOUNDS: &'static str =
            "3 tracks; base {0,2}, auto {false,true}, space {1,3}, min {none,1,3}; scale 2520";
        const GPU_REQUIRED: bool = cfg!(feature = "research-grid-stretch-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0xa076_1d64_78bd_642f) ^ 2);
            let tracks = (0..size.max(1))
                .map(|_| {
                    let base = rng.range(0.0, 120.0);
                    GridStretchTrackInput { base_size: base, is_auto: rng.below(3) != 0 }
                })
                .collect::<Vec<_>>();
            let used: f32 = tracks.iter().map(|track| track.base_size).sum();
            let (available_space, min_size) = if rng.below(2) == 0 {
                (AvailableSpace::Definite(used + rng.range(0.0, 550.0)), None)
            } else {
                let constraint =
                    if rng.below(2) == 0 { AvailableSpace::MinContent } else { AvailableSpace::MaxContent };
                (constraint, Some(used + rng.range(0.0, 550.0)))
            };
            GridStretchAxisInput { available_space, min_size, tracks }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedGridStretchBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.tracks.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.iter().map(|value| *value as f64).collect()
        }
        fn distort(output: &mut Self::Output) {
            distort_f32_values(output);
        }

        fn model_inputs() -> Vec<Self::Input> {
            const U: f32 = 2520.0;
            let mut types = Vec::new();
            for base in [0.0f32, 2.0] {
                for is_auto in [false, true] {
                    types.push(GridStretchTrackInput { base_size: base * U, is_auto });
                }
            }
            let mut inputs = Vec::new();
            for a in &types {
                for b in &types {
                    for c in &types {
                        for space in [1.0f32, 3.0] {
                            for min_size in [None, Some(1.0), Some(3.0)] {
                                inputs.push(GridStretchAxisInput {
                                    available_space: AvailableSpace::Definite(space * U),
                                    min_size: min_size.map(|value| value * U),
                                    tracks: vec![*a, *b, *c],
                                });
                            }
                        }
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::grid_stretch_research::start_capture();
            crate::fixtures::layout_fixtures(&["grid", "blockgrid", "gridflex"], 24, || {});
            taffy::compute::grid_stretch_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            vec![
                GridStretchAxisInput {
                    available_space: AvailableSpace::Definite(100.0),
                    min_size: None,
                    tracks: Vec::new(),
                },
                GridStretchAxisInput {
                    available_space: AvailableSpace::MinContent,
                    min_size: None,
                    tracks: vec![GridStretchTrackInput { base_size: 10.0, is_auto: true }],
                },
            ]
        }

        fn reset_candidate_calls() {
            taffy::compute::grid_stretch_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::grid_stretch_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-grid-stretch-gpu")]
            {
                let solver = taffy::compute::grid_stretch_research_gpu::GpuGridStretchSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-grid-stretch-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-grid-align")]
pub mod grid_align {
    use super::{Rng, distort_f32_values};
    use crate::driver::CandidateAdapter;
    use taffy::compute::grid_align_research::{
        GridAlignAxisInput, GridAlignTrackInput, PreparedGridAlignBatch, research_supported,
    };
    use taffy::geometry::Line;
    use taffy::style::AlignContent;

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedGridAlignBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = GridAlignAxisInput;
        type Output = Vec<f32>;
        const NAME: &'static str = "grid-align";
        const MODEL_BOUNDS: &'static str =
            "3/5 tracks; collapsed {false,true}, 9 align-content keywords, reversed {false,true}";
        const GPU_REQUIRED: bool = cfg!(feature = "research-grid-align-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0xe703_7ed1_a0b4_28db) ^ 3);
            const ALIGNMENTS: [AlignContent; 9] = [
                AlignContent::START,
                AlignContent::END,
                AlignContent::FLEX_START,
                AlignContent::FLEX_END,
                AlignContent::CENTER,
                AlignContent::STRETCH,
                AlignContent::SPACE_BETWEEN,
                AlignContent::SPACE_AROUND,
                AlignContent::SPACE_EVENLY,
            ];
            let tracks = (0..size.max(1))
                .map(|index| GridAlignTrackInput {
                    base_size: if index % 2 == 0 { rng.range(0.0, 20.0) } else { rng.range(0.0, 100.0) },
                    is_collapsed: rng.below(8) == 0,
                })
                .collect::<Vec<_>>();
            let used: f32 = tracks.iter().map(|track| track.base_size).sum();
            GridAlignAxisInput {
                content_box_size: used + rng.range(0.0, 400.0),
                padding: Line { start: rng.range(0.0, 30.0), end: rng.range(0.0, 30.0) },
                border: Line { start: rng.range(0.0, 10.0), end: rng.range(0.0, 10.0) },
                tracks,
                alignment: ALIGNMENTS[rng.below(ALIGNMENTS.len())],
                axis_is_reversed: rng.below(2) == 0,
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedGridAlignBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.tracks.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.iter().map(|value| *value as f64).collect()
        }
        fn distort(output: &mut Self::Output) {
            distort_f32_values(output);
        }

        fn model_inputs() -> Vec<Self::Input> {
            let track_lists = [
                vec![
                    GridAlignTrackInput { base_size: 8.0, is_collapsed: true },
                    GridAlignTrackInput { base_size: 4.0, is_collapsed: false },
                    GridAlignTrackInput { base_size: 8.0, is_collapsed: true },
                ],
                vec![
                    GridAlignTrackInput { base_size: 0.0, is_collapsed: true },
                    GridAlignTrackInput { base_size: 2.0, is_collapsed: false },
                    GridAlignTrackInput { base_size: 0.0, is_collapsed: true },
                ],
                vec![
                    GridAlignTrackInput { base_size: 0.0, is_collapsed: true },
                    GridAlignTrackInput { base_size: 2.0, is_collapsed: true },
                    GridAlignTrackInput { base_size: 0.0, is_collapsed: true },
                ],
            ];
            const ALIGNMENTS: [AlignContent; 9] = [
                AlignContent::START,
                AlignContent::END,
                AlignContent::FLEX_START,
                AlignContent::FLEX_END,
                AlignContent::CENTER,
                AlignContent::STRETCH,
                AlignContent::SPACE_BETWEEN,
                AlignContent::SPACE_AROUND,
                AlignContent::SPACE_EVENLY,
            ];
            let mut inputs = Vec::new();
            for tracks in &track_lists {
                for alignment in ALIGNMENTS {
                    for reversed in [false, true] {
                        inputs.push(GridAlignAxisInput {
                            content_box_size: 12.0,
                            padding: Line { start: 1.0, end: 2.0 },
                            border: Line { start: 0.5, end: 0.5 },
                            tracks: tracks.clone(),
                            alignment,
                            axis_is_reversed: reversed,
                        });
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::grid_align_research::start_capture();
            crate::fixtures::layout_fixtures(&["grid", "blockgrid", "gridflex"], 24, || {});
            taffy::compute::grid_align_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            vec![GridAlignAxisInput {
                content_box_size: 100.0,
                padding: Line { start: 0.0, end: 0.0 },
                border: Line { start: 0.0, end: 0.0 },
                tracks: Vec::new(),
                alignment: AlignContent::START,
                axis_is_reversed: false,
            }]
        }

        fn reset_candidate_calls() {
            taffy::compute::grid_align_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::grid_align_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-grid-align-gpu")]
            {
                let solver = taffy::compute::grid_align_research_gpu::GpuGridAlignSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-grid-align-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-flex-onepass")]
pub mod flex {
    use super::Rng;
    use crate::driver::CandidateAdapter;
    use taffy::compute::flex_research::{FlexItemInput, FlexLineInput, PreparedFlexBatch, onepass_supported};
    use taffy::style::FlexDirection;

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedFlexBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = FlexLineInput;
        type Output = Vec<taffy::compute::flex_research::FlexItemOutput>;
        const NAME: &'static str = "flex";
        const MODEL_BOUNDS: &'static str =
            "3 items; grow {1,2,3}, base {0,2,4}, bounds 4 patterns, width {5,9,13}; scale 2520";
        const GPU_REQUIRED: bool = cfg!(feature = "research-flex-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x8ebc_6af0_9c88_c6e3) ^ 4);
            let items = (0..size.max(1))
                .map(|_| {
                    let basis = rng.range(0.0, 80.0);
                    let lo = rng.range(0.0, 30.0);
                    let hi = lo + rng.range(0.0, 120.0);
                    let clamped = basis.min(hi).max(lo);
                    FlexItemInput {
                        flex_basis: basis,
                        inner_flex_basis: basis,
                        flex_grow: 1.0 + rng.below(4) as f32,
                        flex_shrink: 1.0,
                        min_main: lo,
                        max_main: Some(hi),
                        margin_main: 0.0,
                        hypothetical_inner_main: clamped,
                        hypothetical_outer_main: clamped,
                    }
                })
                .collect::<Vec<_>>();
            let used: f32 = items.iter().map(|item| item.hypothetical_inner_main).sum();
            FlexLineInput {
                dir: FlexDirection::Row,
                gap_main: 0.0,
                inner_main_size: Some(used + 10.0 + rng.range(0.0, 500.0)),
                items,
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(onepass_supported).collect();
            Prepared { batch: PreparedFlexBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.items.len()
        }
        fn supported(input: &Self::Input) -> bool {
            onepass_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.iter().flat_map(|item| [item.target_main as f64, item.outer_target_main as f64]).collect()
        }
        fn distort(output: &mut Self::Output) {
            if let Some(item) = output.first_mut() {
                item.target_main += 10.0;
                item.outer_target_main += 10.0;
            }
        }

        fn model_inputs() -> Vec<Self::Input> {
            const U: f32 = 2520.0;
            let bounds = [(0.0f32, 3.0f32), (0.0, 100.0), (3.0, 3.0)];
            let mut inputs = Vec::new();
            for factor_a in [1.0f32, 2.0] {
                for factor_b in [1.0f32, 2.0] {
                    for base_a in [0.0f32, 2.0] {
                        for base_b in [0.0f32, 2.0] {
                            for &(lo_a, hi_a) in &bounds {
                                for &(lo_b, hi_b) in &bounds {
                                    let specs = [
                                        (factor_a, base_a, lo_a, hi_a),
                                        (factor_b, base_b, lo_b, hi_b),
                                        (1.0, 0.0, 0.0, 100.0),
                                    ];
                                    let items: Vec<_> = specs
                                        .iter()
                                        .map(|&(factor, base, lo, hi)| {
                                            let basis = base * U;
                                            let lo = lo * U;
                                            let hi = hi * U;
                                            FlexItemInput {
                                                flex_basis: basis,
                                                inner_flex_basis: basis,
                                                flex_grow: factor,
                                                flex_shrink: 1.0,
                                                min_main: lo,
                                                max_main: Some(hi),
                                                margin_main: 0.0,
                                                hypothetical_inner_main: basis.min(hi).max(lo),
                                                hypothetical_outer_main: basis.min(hi).max(lo),
                                            }
                                        })
                                        .collect::<Vec<_>>();
                                    let used: f32 = items.iter().map(|item| item.hypothetical_inner_main).sum();
                                    for width in [5.0f32, 9.0, 13.0] {
                                        let width = width * U;
                                        if used < width {
                                            inputs.push(FlexLineInput {
                                                dir: FlexDirection::Row,
                                                gap_main: 0.0,
                                                inner_main_size: Some(width),
                                                items: items.clone(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::flex_research::start_capture();
            crate::fixtures::layout_fixtures(&["flex", "blockflex", "gridflex"], 24, || {});
            taffy::compute::flex_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            let mut input = Self::generate(4, 1);
            input.gap_main = 1.0;
            let mut zero_grow = Self::generate(4, 2);
            zero_grow.items[0].flex_grow = 0.5;
            vec![input, zero_grow]
        }

        fn reset_candidate_calls() {
            taffy::compute::flex_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::flex_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-flex-gpu")]
            {
                let solver = taffy::compute::flex_research_gpu::GpuFlexSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-flex-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-flex-base")]
pub mod flex_base {
    use super::{Rng, distort_f32_values};
    use crate::driver::CandidateAdapter;
    use taffy::compute::flex_base_research::{
        FlexBaseContainerInput, FlexBaseItemInput, FlexBasisInput, PreparedFlexBaseBatch, research_supported,
    };
    use taffy::geometry::{Point, Rect, Size};
    use taffy::style::{AlignSelf, AvailableSpace, FlexDirection, Overflow};
    use taffy::style_helpers::TaffyMaxContent;

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedFlexBaseBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = FlexBaseContainerInput;
        type Output = Vec<taffy::compute::flex_base_research::FlexBaseItemOutput>;
        const NAME: &'static str = "flex-base";
        const MODEL_BOUNDS: &'static str =
            "3 items; definite basis, definite min, min/max/padding/margin finite; scale 2520";
        const GPU_REQUIRED: bool = cfg!(feature = "research-flex-base-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x5899_65cc_7537_4cc3) ^ 5);
            let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
            let items = (0..size.max(1))
                .map(|_| {
                    let basis = rng.range(0.0, 150.0);
                    let min = rng.range(0.0, 40.0);
                    let max = min + rng.range(0.0, 200.0);
                    let padding = rng.range(0.0, 20.0);
                    let margin = rng.range(0.0, 20.0);
                    let mut item = FlexBaseItemInput {
                        size: Size::NONE,
                        min_size: Size::NONE,
                        max_size: Size::NONE,
                        aspect_ratio: None,
                        align_self: AlignSelf::NORMAL,
                        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
                        margin: Rect::ZERO,
                        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
                        padding: Rect::ZERO,
                        border: Rect::ZERO,
                        flex_basis: FlexBasisInput::Definite(basis),
                        measured_max_content_main: 0.0,
                        measured_min_content_main: 0.0,
                    };
                    if matches!(dir, FlexDirection::Row | FlexDirection::RowReverse) {
                        item.min_size.width = Some(min);
                        item.max_size.width = Some(max);
                        item.padding.left = padding;
                        item.margin.left = margin;
                    } else {
                        item.min_size.height = Some(min);
                        item.max_size.height = Some(max);
                        item.padding.top = padding;
                        item.margin.top = margin;
                    }
                    item
                })
                .collect::<Vec<_>>();
            FlexBaseContainerInput {
                dir,
                available_space: Size {
                    width: AvailableSpace::Definite(500.0),
                    height: AvailableSpace::Definite(400.0),
                },
                cross_axis_parent_size: Some(300.0),
                has_definite_cross_size: true,
                is_wrap: rng.below(2) == 0,
                line_count: None,
                gap_cross: rng.range(0.0, 16.0),
                items,
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedFlexBaseBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.items.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output
                .iter()
                .flat_map(|item| {
                    [
                        item.flex_basis as f64,
                        item.inner_flex_basis as f64,
                        if item.flex_basis_is_definite { 1.0 } else { 0.0 },
                        item.resolved_minimum_main_size as f64,
                        item.hypothetical_inner_main as f64,
                        item.hypothetical_outer_main as f64,
                    ]
                })
                .collect()
        }
        fn distort(output: &mut Self::Output) {
            if let Some(item) = output.first_mut() {
                let mut values = [item.flex_basis];
                distort_f32_values(&mut values);
                item.flex_basis = values[0];
            }
        }

        fn model_inputs() -> Vec<Self::Input> {
            const U: f32 = 2520.0;
            let mut inputs = Vec::new();
            for dir in [FlexDirection::Row, FlexDirection::Column] {
                let mut items = Vec::new();
                for basis in [0.0f32, 2.0] {
                    for min_style in [0.0f32, 3.0] {
                        for max_main in [None, Some(2.0f32)] {
                            for pbs in [0.0f32, 1.0] {
                                for margin in [0.0f32, 1.0] {
                                    let mut item = FlexBaseItemInput {
                                        size: Size::NONE,
                                        min_size: Size::NONE,
                                        max_size: Size::NONE,
                                        aspect_ratio: None,
                                        align_self: AlignSelf::NORMAL,
                                        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
                                        margin: Rect::ZERO,
                                        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
                                        padding: Rect::ZERO,
                                        border: Rect::ZERO,
                                        flex_basis: FlexBasisInput::Definite(basis * U),
                                        measured_max_content_main: 0.0,
                                        measured_min_content_main: 0.0,
                                    };
                                    if matches!(dir, FlexDirection::Row | FlexDirection::RowReverse) {
                                        item.min_size.width = Some(min_style * U);
                                        item.max_size.width = max_main.map(|value| value * U);
                                        item.padding.left = pbs * U;
                                        item.margin.left = margin * U;
                                    } else {
                                        item.min_size.height = Some(min_style * U);
                                        item.max_size.height = max_main.map(|value| value * U);
                                        item.padding.top = pbs * U;
                                        item.margin.top = margin * U;
                                    }
                                    items.push(item);
                                }
                            }
                        }
                    }
                }
                for first in &items {
                    for second in items.iter().take(8) {
                        inputs.push(FlexBaseContainerInput {
                            dir,
                            available_space: Size::MAX_CONTENT,
                            cross_axis_parent_size: Some(200.0 * U),
                            has_definite_cross_size: true,
                            is_wrap: false,
                            line_count: None,
                            gap_cross: 0.0,
                            items: vec![*first, *second],
                        });
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::flex_base_research::start_capture();
            crate::fixtures::layout_fixtures(&["flex", "blockflex", "gridflex"], 24, || {});
            taffy::compute::flex_base_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            let mut empty = Self::generate(2, 1);
            empty.items.clear();
            let mut measured = Self::generate(2, 2);
            measured.items[0].flex_basis = FlexBasisInput::Measure(None);
            vec![empty, measured]
        }

        fn reset_candidate_calls() {
            taffy::compute::flex_base_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::flex_base_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-flex-base-gpu")]
            {
                let solver = taffy::compute::flex_base_research_gpu::GpuFlexBaseSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-flex-base-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-flex-lines")]
pub mod flex_lines {
    use super::Rng;
    use crate::driver::CandidateAdapter;
    use taffy::compute::flex_lines_research::{
        FlexLinesContainerInput, FlexLinesOutput, PreparedFlexLinesBatch, research_supported,
    };
    use taffy::style::{AvailableSpace, FlexDirection};

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedFlexLinesBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = FlexLinesContainerInput;
        type Output = FlexLinesOutput;
        const NAME: &'static str = "flex-lines";
        const MODEL_BOUNDS: &'static str =
            "2 items; sizes {0,2}, gaps {0,1}, constraints definite/min/max-content, wrap flags";
        const GPU_REQUIRED: bool = cfg!(feature = "research-flex-lines-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x1c8b_f9a3_4d2e_6f71) ^ 6);
            let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
            let items = (0..size.max(1)).map(|_| rng.range(0.0, 120.0)).collect::<Vec<_>>();
            let used: f32 = items.iter().sum();
            FlexLinesContainerInput {
                dir,
                is_wrap: true,
                known_main_size_is_definite: true,
                has_definite_main_size: true,
                available_space_main: AvailableSpace::Definite(used / 2.0 + rng.range(0.0, 200.0)),
                min_size_main: None,
                max_size_main: None,
                gap_main: rng.range(0.0, 12.0),
                item_hypothetical_outer_main: items,
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedFlexLinesBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.item_hypothetical_outer_main.len()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output.line_item_counts.iter().map(|count| *count as f64).collect()
        }
        fn distort(output: &mut Self::Output) {
            if let Some(count) = output.line_item_counts.first_mut() {
                *count += 1;
            }
        }

        fn model_inputs() -> Vec<Self::Input> {
            let mut inputs = Vec::new();
            for first in [0.0f32, 2.0] {
                for second in [0.0f32, 2.0] {
                    for gap in [0.0f32, 1.0] {
                        for space in
                            [AvailableSpace::Definite(2.0), AvailableSpace::MinContent, AvailableSpace::MaxContent]
                        {
                            for dir in [FlexDirection::Row, FlexDirection::Column] {
                                for is_wrap in [false, true] {
                                    for known in [false, true] {
                                        inputs.push(FlexLinesContainerInput {
                                            dir,
                                            is_wrap,
                                            known_main_size_is_definite: known,
                                            has_definite_main_size: known,
                                            available_space_main: space,
                                            min_size_main: if known { None } else { Some(1.0) },
                                            max_size_main: if is_wrap { Some(3.0) } else { None },
                                            gap_main: gap,
                                            item_hypothetical_outer_main: vec![first, second],
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::flex_lines_research::start_capture();
            crate::fixtures::layout_fixtures(&["flex", "blockflex", "gridflex"], 24, || {});
            taffy::compute::flex_lines_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            let mut empty = Self::generate(2, 1);
            empty.item_hypothetical_outer_main.clear();
            let mut nan = Self::generate(2, 2);
            nan.item_hypothetical_outer_main[0] = f32::NAN;
            vec![empty, nan]
        }

        fn reset_candidate_calls() {
            taffy::compute::flex_lines_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::flex_lines_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-flex-lines-gpu")]
            {
                let solver = taffy::compute::flex_lines_research_gpu::GpuFlexLinesSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-flex-lines-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-flex-align")]
pub mod flex_align {
    use super::Rng;
    use crate::driver::CandidateAdapter;
    use taffy::compute::flex_align_research::{
        FlexAlignContainerInput, FlexAlignItemInput, FlexAlignLineInput, FlexAlignOutput, PreparedFlexAlignBatch,
        research_supported,
    };
    use taffy::geometry::{Rect, Size};
    use taffy::style::{
        AlignContent, AlignContentKeyword, AlignItems, AlignItemsKeyword, AlignmentSafety, Direction, FlexDirection,
    };

    fn keyword(kind: AlignContentKeyword, safe: bool) -> AlignContent {
        AlignContent { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
    }

    fn self_align(kind: AlignItemsKeyword, safe: bool) -> AlignItems {
        AlignItems { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
    }

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedFlexAlignBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = FlexAlignContainerInput;
        type Output = FlexAlignOutput;
        const NAME: &'static str = "flex-align";
        const MODEL_BOUNDS: &'static str =
            "prepared main/cross alignment; resolved keywords, finite lengths, non-empty lines/items";
        const GPU_REQUIRED: bool = cfg!(feature = "research-flex-align-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x9ddf_ea1b_2f3c_4d5e) ^ 13);
            let dir = if seed % 3 == 0 { FlexDirection::Column } else { FlexDirection::Row };
            let items = (0..size.max(1))
                .map(|index| FlexAlignItemInput {
                    outer_target_size: Size { width: rng.range(20.0, 120.0), height: rng.range(20.0, 120.0) },
                    margin: Rect {
                        left: rng.range(0.0, 6.0),
                        right: rng.range(0.0, 6.0),
                        top: rng.range(0.0, 6.0),
                        bottom: rng.range(0.0, 6.0),
                    },
                    margin_is_auto: Rect {
                        left: index == 0 && rng.below(3) == 0,
                        right: index + 1 == size && rng.below(3) == 0,
                        top: index == 0 && rng.below(4) == 0,
                        bottom: index + 1 == size && rng.below(4) == 0,
                    },
                    offset_main: 0.0,
                    offset_cross: 0.0,
                    baseline: rng.range(0.0, 80.0),
                    align_self: self_align(
                        if index % 4 == 0 { AlignItemsKeyword::Baseline } else { AlignItemsKeyword::Center },
                        rng.below(5) == 0,
                    ),
                })
                .collect::<Vec<_>>();
            FlexAlignContainerInput {
                dir,
                layout_direction: Direction::Ltr,
                is_wrap_reverse: seed % 4 == 0,
                is_wrap: true,
                gap_main: rng.range(0.0, 8.0),
                gap_cross: rng.range(0.0, 8.0),
                inner_container_size: Size { width: rng.range(200.0, 400.0), height: rng.range(100.0, 250.0) },
                justify_content: keyword(AlignContentKeyword::SpaceBetween, false),
                align_content: keyword(AlignContentKeyword::SpaceAround, false),
                total_line_cross_size: rng.range(60.0, 160.0),
                lines: vec![FlexAlignLineInput { cross_size: rng.range(60.0, 140.0), items }],
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedFlexAlignBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }
        fn input_size(input: &Self::Input) -> usize {
            input.lines.iter().map(|line| line.items.len()).sum()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output
                .lines
                .iter()
                .flat_map(|line| {
                    let mut values = vec![line.offset_cross as f64];
                    for item in &line.items {
                        values.extend([
                            item.margin.left as f64,
                            item.margin.right as f64,
                            item.margin.top as f64,
                            item.margin.bottom as f64,
                            item.offset_main as f64,
                            item.offset_cross as f64,
                        ]);
                    }
                    values
                })
                .collect()
        }
        fn distort(output: &mut Self::Output) {
            if let Some(item) = output.lines.first_mut().and_then(|line| line.items.first_mut()) {
                item.offset_main += 10.0;
            }
        }

        fn model_inputs() -> Vec<Self::Input> {
            let mut inputs = Vec::new();
            for seed in 0..16 {
                let mut input = Self::generate(2, seed);
                if seed % 2 == 0 {
                    input.lines[0].items[0].margin_is_auto.left = true;
                }
                if seed % 3 == 0 {
                    input.lines[0].cross_size = 44.0;
                }
                inputs.push(input);
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::flex_align_research::start_capture();
            crate::fixtures::layout_fixtures(&["flex", "blockflex", "gridflex"], 24, || {});
            taffy::compute::flex_align_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            let mut empty = Self::generate(2, 1);
            empty.lines.clear();
            let mut nan = Self::generate(2, 2);
            nan.lines[0].items[0].outer_target_size.width = f32::NAN;
            vec![empty, nan]
        }

        fn reset_candidate_calls() {
            taffy::compute::flex_align_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::flex_align_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-flex-align-gpu")]
            {
                let solver = taffy::compute::flex_align_research_gpu::GpuFlexAlignSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-flex-align-gpu"))]
            {
                Ok(None)
            }
        }
    }
}

#[cfg(feature = "research-flex-cross")]
pub mod flex_cross {
    use super::Rng;
    use crate::driver::CandidateAdapter;
    use taffy::compute::flex_cross_research::{
        CrossSizeStyle, FlexCrossContainerInput, FlexCrossItemInput, FlexCrossLineInput, FlexCrossOutput,
        PreparedFlexCrossBatch, research_supported,
    };
    use taffy::geometry::{Point, Rect, Size};
    use taffy::style::{AlignSelf, AvailableSpace, FlexDirection, Overflow};

    pub struct Adapter;
    pub struct Prepared {
        batch: PreparedFlexCrossBatch,
        supported: Vec<bool>,
    }
    impl CandidateAdapter for Adapter {
        type Input = FlexCrossContainerInput;
        type Output = FlexCrossOutput;
        const NAME: &'static str = "flex-cross";
        const MODEL_BOUNDS: &'static str =
            "prepared cross sizes; cross style auto/stretch/length, baselines, wrap/definite flags";
        const GPU_REQUIRED: bool = cfg!(feature = "research-flex-cross-gpu");
        fn generate(size: usize, seed: u64) -> Self::Input {
            let mut rng = Rng(seed.wrapping_mul(0x9ddf_ea1b_2f3c_4d5e) ^ 7);
            let dir = FlexDirection::Row;
            let items = (0..size.max(1))
                .map(|_| FlexCrossItemInput {
                    target_size: Size { width: 60.0, height: 40.0 },
                    size: Size { width: Some(rng.range(20.0, 120.0)), height: None },
                    cross_size_style: CrossSizeStyle::Auto,
                    min_size: Size::NONE,
                    max_size: Size::NONE,
                    aspect_ratio: None,
                    align_self: AlignSelf::NORMAL,
                    overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
                    margin: Rect { left: 0.0, right: 0.0, top: 2.0, bottom: rng.range(0.0, 10.0) },
                    margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
                    padding: Rect { left: 0.0, right: 0.0, top: rng.range(0.0, 10.0), bottom: 0.0 },
                    border: Rect::ZERO,
                    flex_basis_is_definite: true,
                    hypothetical_inner_size: Size { width: 60.0, height: 0.0 },
                    hypothetical_outer_size: Size { width: 60.0, height: 0.0 },
                    measured_cross_size: rng.range(10.0, 80.0),
                    baseline_height: rng.range(10.0, 60.0),
                    baseline_first: Some(rng.range(0.0, 30.0)),
                    baseline: 0.0,
                })
                .collect::<Vec<_>>();
            let node_cross = Some(rng.range(80.0, 300.0));
            FlexCrossContainerInput {
                dir,
                is_wrap: rng.below(2) == 0,
                line_count: None,
                gap_cross: 0.0,
                node_size: Size { width: None, height: node_cross },
                min_size: Size::NONE,
                max_size: Size::NONE,
                content_box_inset: Rect::ZERO,
                node_inner_size: Size { width: Some(300.0), height: Some(200.0) },
                container_size: Size { width: 300.0, height: 200.0 },
                available_space: Size {
                    width: AvailableSpace::Definite(300.0),
                    height: AvailableSpace::Definite(200.0),
                },
                has_definite_main_size: true,
                has_definite_cross_size: node_cross.is_some(),
                lines: vec![FlexCrossLineInput { items }],
            }
        }
        type Prepared = Prepared;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            let supported = inputs.iter().map(research_supported).collect();
            Prepared { batch: PreparedFlexCrossBatch::new(inputs), supported }
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.batch.solve_research();
        }
        fn reset(prepared: &mut Self::Prepared) {
            prepared.batch.reset();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>> {
            prepared
                .batch
                .outputs()
                .into_iter()
                .zip(prepared.supported.iter())
                .map(|(output, &supported)| if supported { Some(output) } else { None })
                .collect()
        }
        fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.batch.outputs()
        }

        fn input_size(input: &Self::Input) -> usize {
            input.lines.iter().map(|line| line.items.len()).sum()
        }
        fn supported(input: &Self::Input) -> bool {
            research_supported(input)
        }
        fn measure(output: &Self::Output) -> Vec<f64> {
            output
                .lines
                .iter()
                .flat_map(|line| {
                    let mut values = vec![line.cross_size as f64];
                    for item in &line.items {
                        values.extend([
                            item.hypothetical_inner.width as f64,
                            item.hypothetical_inner.height as f64,
                            item.hypothetical_outer.width as f64,
                            item.hypothetical_outer.height as f64,
                            item.baseline as f64,
                        ]);
                    }
                    values
                })
                .collect()
        }
        fn distort(output: &mut Self::Output) {
            if let Some(line) = output.lines.first_mut() {
                line.cross_size += 10.0;
            }
        }

        fn model_inputs() -> Vec<Self::Input> {
            let mut inputs = Vec::new();
            for seed in 0..16 {
                let mut input = Self::generate(2, seed);
                input.is_wrap = seed % 2 == 0;
                if seed % 3 == 0 {
                    for item in &mut input.lines[0].items {
                        item.cross_size_style = CrossSizeStyle::Stretch;
                    }
                }
                inputs.push(input);
            }
            inputs
        }
        fn captured_inputs() -> Vec<Self::Input> {
            taffy::compute::flex_cross_research::start_capture();
            crate::fixtures::layout_fixtures(&["flex", "blockflex", "gridflex"], 24, || {});
            taffy::compute::flex_cross_research::stop_capture()
        }
        fn unsupported_inputs() -> Vec<Self::Input> {
            let mut empty = Self::generate(2, 1);
            empty.lines.clear();
            let mut nan = Self::generate(2, 2);
            nan.lines[0].items[0].measured_cross_size = f32::NAN;
            vec![empty, nan]
        }

        fn reset_candidate_calls() {
            taffy::compute::flex_cross_research::reset_candidate_calls();
        }
        fn candidate_calls() -> usize {
            taffy::compute::flex_cross_research::candidate_calls()
        }
        fn gpu_solver() -> crate::driver::GpuSolverResult<Self::Input, Self::Output> {
            #[cfg(feature = "research-flex-cross-gpu")]
            {
                let solver = taffy::compute::flex_cross_research_gpu::GpuFlexCrossSolver::new()?;
                Ok(Some(Box::new(move |inputs: &[Self::Input]| solver.solve_batch_timed(inputs))))
            }
            #[cfg(not(feature = "research-flex-cross-gpu"))]
            {
                Ok(None)
            }
        }
    }
}
