//! Stock adapters (person-owned). Each adapter builds all Taffy arguments
//! outside the timed region and calls Taffy's stock stage function.

use crate::driver::StockAdapter;

#[cfg(feature = "research-grid-maximise")]
pub mod grid_maximise {
    use super::StockAdapter;
    use taffy::compute::grid_maximise_research::{GridMaximiseAxisInput, PreparedGridMaximiseBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = GridMaximiseAxisInput;
        type Output = Vec<f32>;
        type Prepared = PreparedGridMaximiseBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedGridMaximiseBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-grid-fr")]
pub mod grid_fr {
    use super::StockAdapter;
    use taffy::compute::grid_fr_research::{GridFrAxisInput, PreparedGridBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = GridFrAxisInput;
        type Output = Vec<f32>;
        type Prepared = PreparedGridBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedGridBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-grid-stretch")]
pub mod grid_stretch {
    use super::StockAdapter;
    use taffy::compute::grid_stretch_research::{GridStretchAxisInput, PreparedGridStretchBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = GridStretchAxisInput;
        type Output = Vec<f32>;
        type Prepared = PreparedGridStretchBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedGridStretchBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-grid-align")]
pub mod grid_align {
    use super::StockAdapter;
    use taffy::compute::grid_align_research::{GridAlignAxisInput, PreparedGridAlignBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = GridAlignAxisInput;
        type Output = Vec<f32>;
        type Prepared = PreparedGridAlignBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedGridAlignBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-flex-onepass")]
pub mod flex {
    use super::StockAdapter;
    use taffy::compute::flex_research::{FlexItemOutput, FlexLineInput, PreparedFlexBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = FlexLineInput;
        type Output = Vec<FlexItemOutput>;
        type Prepared = PreparedFlexBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedFlexBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-flex-base")]
pub mod flex_base {
    use super::StockAdapter;
    use taffy::compute::flex_base_research::{FlexBaseContainerInput, FlexBaseItemOutput, PreparedFlexBaseBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = FlexBaseContainerInput;
        type Output = Vec<FlexBaseItemOutput>;
        type Prepared = PreparedFlexBaseBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedFlexBaseBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.stock_outputs()
        }
    }
}

#[cfg(feature = "research-flex-lines")]
pub mod flex_lines {
    use super::StockAdapter;
    use taffy::compute::flex_lines_research::{FlexLinesContainerInput, FlexLinesOutput, PreparedFlexLinesBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = FlexLinesContainerInput;
        type Output = FlexLinesOutput;
        type Prepared = PreparedFlexLinesBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedFlexLinesBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-flex-align")]
pub mod flex_align {
    use super::StockAdapter;
    use taffy::compute::flex_align_research::{FlexAlignContainerInput, FlexAlignOutput, PreparedFlexAlignBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = FlexAlignContainerInput;
        type Output = FlexAlignOutput;
        type Prepared = PreparedFlexAlignBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedFlexAlignBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}

#[cfg(feature = "research-flex-cross")]
pub mod flex_cross {
    use super::StockAdapter;
    use taffy::compute::flex_cross_research::{FlexCrossContainerInput, FlexCrossOutput, PreparedFlexCrossBatch};

    pub struct Stock;
    impl StockAdapter for Stock {
        type Input = FlexCrossContainerInput;
        type Output = FlexCrossOutput;
        type Prepared = PreparedFlexCrossBatch;
        fn prepare(inputs: &[Self::Input]) -> Self::Prepared {
            PreparedFlexCrossBatch::new(inputs)
        }
        fn run(prepared: &mut Self::Prepared) {
            prepared.solve_stock();
        }
        fn collect(prepared: &Self::Prepared) -> Vec<Self::Output> {
            prepared.outputs()
        }
    }
}
