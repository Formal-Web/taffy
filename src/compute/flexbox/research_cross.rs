//! Research harness for CSS Flexbox §9.4 cross size determination:
//! hypothetical item cross sizes (`determine_hypothetical_cross_size`),
//! baseline calculation (`calculate_children_base_lines`) and line cross sizes
//! (`calculate_cross_size`). The prepared input supplies the child measurement
//! results that the stock stages request through the layout tree; inputs
//! outside the finite prepared domain fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::{AlgoConstants, FlexItem, FlexLine};
use crate::compute::common::alignment::child_first_baseline;
use crate::compute::common::sizing_keyword::SizingKeywordResolution;
use crate::geometry::{Line, Point, Rect, Size};
use crate::style::{
    AlignContent, AlignItems, AlignSelf, AvailableSpace, Contain, Dimension, Direction, ExpandedDimension,
    FlexDirection, JustifyContent, Overflow,
};
use crate::style_helpers::TaffyMaxContent;
use crate::tree::{
    Baselines, LayoutFlexboxContainer, LayoutInput, LayoutOutput, LayoutPartialTree, NodeId, OofCandidates,
    RequestedAxis, RunMode, SizingMode, TraversePartialTree,
};
use crate::util::MaybeMath;
use crate::util::sys::DefaultCheapStr;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// The prepared inputs for one flex container's cross size determination.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCrossContainerInput {
    /// The container's flex direction.
    pub dir: FlexDirection,
    /// Whether wrapping is enabled.
    pub is_wrap: bool,
    /// Requested minimum line count (`flex-line-count`) when balance divides cross space.
    pub line_count: Option<u16>,
    /// The container's cross-axis gap.
    pub gap_cross: f32,
    /// The container's known dimensions.
    pub node_size: Size<Option<f32>>,
    /// The container's resolved minimum size.
    pub min_size: Size<Option<f32>>,
    /// The container's resolved maximum size.
    pub max_size: Size<Option<f32>>,
    /// The space between content box and border box.
    pub content_box_inset: Rect<f32>,
    /// The container's inner size, if known.
    pub node_inner_size: Size<Option<f32>>,
    /// The container's size used for child available main space.
    pub container_size: Size<f32>,
    /// The available space for sizing children.
    pub available_space: Size<AvailableSpace>,
    /// Whether the container has a definite main size.
    pub has_definite_main_size: bool,
    /// Whether the container has a definite cross size.
    pub has_definite_cross_size: bool,
    /// The collected flex lines and their items.
    pub lines: Vec<FlexCrossLineInput>,
}

/// Prepared inputs for one flex line.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCrossLineInput {
    /// The items on the line, in order.
    pub items: Vec<FlexCrossItemInput>,
}

/// The cross-axis sizing keyword state of an item, prepared from its style.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossSizeStyle {
    /// Not a sizing keyword (auto, length, percentage, content).
    Other,
    /// The `auto` keyword.
    Auto,
    /// The `stretch` keyword.
    Stretch,
    /// The `min-content` keyword.
    MinContent,
    /// The `max-content` keyword.
    MaxContent,
    /// `fit-content(<length>)`.
    FitContentPx(f32),
    /// `fit-content(<percentage>)`.
    FitContentPercent(f32),
    /// The `fit-content` keyword.
    FitContentKeyword,
    /// `fit-content(calc(...))`, which has no prepared representation.
    UnsupportedCalc,
}

impl CrossSizeStyle {
    fn from_dimension(dimension: Dimension) -> Self {
        match dimension.expand() {
            ExpandedDimension::Auto => Self::Auto,
            ExpandedDimension::Stretch => Self::Stretch,
            ExpandedDimension::MinContent => Self::MinContent,
            ExpandedDimension::MaxContent => Self::MaxContent,
            ExpandedDimension::FitContentPx(value) => Self::FitContentPx(value),
            ExpandedDimension::FitContentPercent(value) => Self::FitContentPercent(value),
            ExpandedDimension::FitContent => Self::FitContentKeyword,
            #[cfg(feature = "calc")]
            ExpandedDimension::FitContentCalc(_) => Self::UnsupportedCalc,
            ExpandedDimension::Length(_) | ExpandedDimension::Percent(_) | ExpandedDimension::Content => Self::Other,
            #[cfg(feature = "calc")]
            ExpandedDimension::Calc(_) => Self::Other,
        }
    }

    fn is_auto(self) -> bool {
        matches!(self, Self::Auto | Self::UnsupportedCalc)
    }

    fn is_stretch(self) -> bool {
        matches!(self, Self::Stretch)
    }
}

/// Resolve a prepared cross sizing keyword without tree calc resolution.
fn resolve_cross_keyword(
    style: CrossSizeStyle,
    stretch_size: Option<f32>,
    percent_resolution_basis: Option<f32>,
) -> Option<SizingKeywordResolution> {
    match style {
        CrossSizeStyle::MinContent => Some(SizingKeywordResolution::Measure(AvailableSpace::MinContent)),
        CrossSizeStyle::MaxContent => Some(SizingKeywordResolution::Measure(AvailableSpace::MaxContent)),
        CrossSizeStyle::FitContentPx(value) => Some(SizingKeywordResolution::Measure(AvailableSpace::Definite(value))),
        CrossSizeStyle::FitContentPercent(value) => percent_resolution_basis
            .map(|basis| SizingKeywordResolution::Measure(AvailableSpace::Definite(basis * value))),
        CrossSizeStyle::FitContentKeyword => {
            stretch_size.map(|size| SizingKeywordResolution::Measure(AvailableSpace::Definite(size)))
        }
        CrossSizeStyle::Stretch => stretch_size.map(SizingKeywordResolution::Exact),
        CrossSizeStyle::Other | CrossSizeStyle::Auto | CrossSizeStyle::UnsupportedCalc => None,
    }
}

/// Prepared inputs for one flex item at the cross size stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexCrossItemInput {
    /// The item's used main size (and pre-cross target size).
    pub target_size: Size<f32>,
    /// The resolved item size.
    pub size: Size<Option<f32>>,
    /// The prepared cross-axis sizing keyword state.
    pub cross_size_style: CrossSizeStyle,
    /// The resolved item min size.
    pub min_size: Size<Option<f32>>,
    /// The resolved item max size.
    pub max_size: Size<Option<f32>>,
    /// The item's intrinsic aspect ratio.
    pub aspect_ratio: Option<f32>,
    /// The item's resolved self-alignment.
    pub align_self: AlignSelf,
    /// The item's overflow style.
    pub overflow: Point<Overflow>,
    /// The item's resolved margins.
    pub margin: Rect<f32>,
    /// Which margins are auto.
    pub margin_is_auto: Rect<bool>,
    /// The item's resolved padding.
    pub padding: Rect<f32>,
    /// The item's resolved border.
    pub border: Rect<f32>,
    /// Whether the used flex basis is definite.
    pub flex_basis_is_definite: bool,
    /// The item's hypothetical inner size before the cross stage.
    pub hypothetical_inner_size: Size<f32>,
    /// The item's hypothetical outer size before the cross stage.
    pub hypothetical_outer_size: Size<f32>,
    /// Prepared child layout cross measurement result.
    pub measured_cross_size: f32,
    /// Prepared child layout height for the baseline measurement.
    pub baseline_height: f32,
    /// Prepared child layout first baseline for the baseline measurement.
    pub baseline_first: Option<f32>,
    /// The item's current baseline (zero before the baseline stage).
    pub baseline: f32,
}

/// Observable outputs for one flex item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexCrossItemOutput {
    /// Hypothetical inner size after cross size determination.
    pub hypothetical_inner: Size<f32>,
    /// Hypothetical outer size after cross size determination.
    pub hypothetical_outer: Size<f32>,
    /// Item baseline used by line cross sizing.
    pub baseline: f32,
}

/// Observable outputs for one flex line.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCrossLineOutput {
    /// Per-item outputs in item order.
    pub items: Vec<FlexCrossItemOutput>,
    /// The used cross size of the line.
    pub cross_size: f32,
}

/// The observable outputs of cross size determination for one container.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexCrossOutput {
    /// Per-line outputs in line order.
    pub lines: Vec<FlexCrossLineOutput>,
}

/// The container constants shared by the three cross stages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrossContext {
    pub dir: FlexDirection,
    pub is_wrap: bool,
    pub line_count: Option<u16>,
    pub gap_cross: f32,
    pub node_size: Size<Option<f32>>,
    pub min_size: Size<Option<f32>>,
    pub max_size: Size<Option<f32>>,
    pub content_box_inset: Rect<f32>,
    pub node_inner_size: Size<Option<f32>>,
    pub container_size: Size<f32>,
    pub available_space: Size<AvailableSpace>,
    pub has_definite_main_size: bool,
    pub has_definite_cross_size: bool,
}

/// Scalar fields packed for the GPU cross-size kernels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuFlexCrossItemFields {
    pub skip: f32,
    pub may_measure: f32,
    pub definite_inner: f32,
    pub measured_cross: f32,
    pub has_tmin: f32,
    pub tmin: f32,
    pub has_tmax: f32,
    pub tmax: f32,
    pub padding_border_cross: f32,
    pub margin_cross: f32,
    pub initial_inner_cross: f32,
    pub initial_outer_cross: f32,
    pub participates: f32,
    pub baseline_measure: f32,
    pub margin_top: f32,
    pub _pad: f32,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuFlexCrossLineFields {
    pub line_known_cross: f32,
    pub wrap: f32,
    pub is_row: f32,
    pub node_cross: f32,
    pub has_min_cross: f32,
    pub min_cross: f32,
    pub has_max_cross: f32,
    pub max_cross: f32,
    pub padding_border_cross: f32,
    pub participant_count: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

static CANDIDATE_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Reset the candidate-call counter used by the shared driver self-test.
pub fn reset_candidate_calls() {
    CANDIDATE_CALLS.store(0, Ordering::Relaxed);
}

/// Number of entries into candidate code since the last reset.
pub fn candidate_calls() -> usize {
    CANDIDATE_CALLS.load(Ordering::Relaxed)
}

fn record_candidate_call() {
    CANDIDATE_CALLS.fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CAPTURED_CONTAINERS: RefCell<Vec<FlexCrossContainerInput>> = const { RefCell::new(Vec::new()) };
    /// Set while the public stock reference runner invokes the underlying stock
    /// stages, so the Taffy integration hooks do not intercept them.
    static STOCK_REFERENCE_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

struct StockReferenceGuard(bool);

impl StockReferenceGuard {
    fn enter() -> Self {
        let previous = STOCK_REFERENCE_ACTIVE.with(|active| active.replace(true));
        Self(previous)
    }
}

impl Drop for StockReferenceGuard {
    fn drop(&mut self) {
        STOCK_REFERENCE_ACTIVE.with(|active| active.set(self.0));
    }
}

/// Whether the public stock reference path is currently running.
pub(super) fn stock_reference_active() -> bool {
    STOCK_REFERENCE_ACTIVE.with(|active| active.get())
}

/// Start recording cross-size stage inputs on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().clear());
}

/// Stop recording and return the containers captured since [`start_capture`].
pub fn stop_capture() -> Vec<FlexCrossContainerInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().drain(..).collect())
}

fn context_from_constants(
    constants: &AlgoConstants,
    node_size: Size<Option<f32>>,
    available_space: Size<AvailableSpace>,
) -> CrossContext {
    CrossContext {
        dir: constants.dir,
        is_wrap: constants.is_wrap,
        line_count: {
            #[cfg(feature = "flexbox_balance")]
            {
                constants.line_count
            }
            #[cfg(not(feature = "flexbox_balance"))]
            {
                None
            }
        },
        gap_cross: constants.gap.cross(constants.dir),
        node_size,
        min_size: constants.min_size,
        max_size: constants.max_size,
        content_box_inset: constants.content_box_inset,
        node_inner_size: constants.node_inner_size,
        container_size: constants.container_size,
        available_space,
        has_definite_main_size: constants.has_definite_main_size,
        has_definite_cross_size: constants.has_definite_cross_size,
    }
}

fn context_from_input(input: &FlexCrossContainerInput) -> CrossContext {
    CrossContext {
        dir: input.dir,
        is_wrap: input.is_wrap,
        line_count: input.line_count,
        gap_cross: input.gap_cross,
        node_size: input.node_size,
        min_size: input.min_size,
        max_size: input.max_size,
        content_box_inset: input.content_box_inset,
        node_inner_size: input.node_inner_size,
        container_size: input.container_size,
        available_space: input.available_space,
        has_definite_main_size: input.has_definite_main_size,
        has_definite_cross_size: input.has_definite_cross_size,
    }
}

fn prepared_item_from_flex_item(item: &FlexItem, dir: FlexDirection) -> FlexCrossItemInput {
    FlexCrossItemInput {
        target_size: item.target_size,
        size: item.size,
        cross_size_style: CrossSizeStyle::from_dimension(item.size_style.cross(dir)),
        min_size: item.min_size,
        max_size: item.max_size,
        aspect_ratio: item.aspect_ratio,
        align_self: item.align_self,
        overflow: item.overflow,
        margin: item.margin,
        margin_is_auto: item.margin_is_auto,
        padding: item.padding,
        border: item.border,
        flex_basis_is_definite: item.flex_basis_is_definite,
        hypothetical_inner_size: item.hypothetical_inner_size,
        hypothetical_outer_size: item.hypothetical_outer_size,
        measured_cross_size: item.hypothetical_inner_size.cross(dir),
        baseline_height: if item.participates_in_baseline_alignment(dir) {
            (item.baseline - item.margin.top).max(0.0)
        } else {
            0.0
        },
        baseline_first: None,
        baseline: item.baseline,
    }
}

/// Record a container after the three cross stages, reconstructing the prepared
/// measurement seams from the resulting item state.
pub(super) fn capture_after_cross_stages(
    constants: &AlgoConstants,
    node_size: Size<Option<f32>>,
    available_space: Size<AvailableSpace>,
    flex_lines: &[FlexLine<'_>],
) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    let ctx = context_from_constants(constants, node_size, available_space);
    let lines = flex_lines
        .iter()
        .map(|line| FlexCrossLineInput {
            items: line
                .items
                .iter()
                .map(|item| {
                    let mut prepared = prepared_item_from_flex_item(item, constants.dir);
                    prepared.baseline = 0.0;
                    prepared
                })
                .collect(),
        })
        .collect();
    let input = FlexCrossContainerInput {
        dir: ctx.dir,
        is_wrap: ctx.is_wrap,
        line_count: ctx.line_count,
        gap_cross: ctx.gap_cross,
        node_size: ctx.node_size,
        min_size: ctx.min_size,
        max_size: ctx.max_size,
        content_box_inset: ctx.content_box_inset,
        node_inner_size: ctx.node_inner_size,
        container_size: ctx.container_size,
        available_space: ctx.available_space,
        has_definite_main_size: ctx.has_definite_main_size,
        has_definite_cross_size: ctx.has_definite_cross_size,
        lines,
    };
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().push(input));
}

fn divided_cross_space(ctx: &CrossContext, cross_available_space: f32) -> f32 {
    if let Some(line_count) = ctx.line_count
        && line_count > 1
    {
        let line_count = line_count as f32;
        return (cross_available_space - (line_count - 1.0) * ctx.gap_cross) / line_count;
    }
    cross_available_space
}

fn is_stretched(ctx: &CrossContext, item: &FlexCrossItemInput) -> bool {
    let dir = ctx.dir;
    let cross_size = item.cross_size_style;
    !item.margin_is_auto.cross_start(dir)
        && !item.margin_is_auto.cross_end(dir)
        && (cross_size.is_stretch() || (item.align_self == AlignSelf::STRETCH && cross_size.is_auto()))
}

fn participates_in_baseline(ctx: &CrossContext, item: &FlexCrossItemInput) -> bool {
    let dir = ctx.dir;
    item.align_self == AlignSelf::BASELINE
        && !item.margin_is_auto.cross_start(dir)
        && !item.margin_is_auto.cross_end(dir)
}

fn known_dimension_definiteness(ctx: &CrossContext, item: &FlexCrossItemInput) -> Size<bool> {
    let dir = ctx.dir;
    let height_is_definite = if dir.is_row() {
        let has_cross_auto_margins = item.margin_is_auto.cross_start(dir) || item.margin_is_auto.cross_end(dir);
        let cross_size = item.cross_size_style;
        let stretched = !has_cross_auto_margins
            && (cross_size.is_stretch() || (item.align_self == AlignSelf::STRETCH && cross_size.is_auto()));
        stretched || item.size.cross(dir).is_some()
    } else {
        ctx.has_definite_main_size || item.flex_basis_is_definite
    };
    Size { width: true, height: height_is_definite }
}

fn line_cross_size_is_known(ctx: &CrossContext) -> bool {
    !ctx.is_wrap && ctx.node_size.cross(ctx.dir).is_some()
}

/// Resolve one item's hypothetical cross size using a prepared measurement.
pub(crate) fn solve_hypothetical_cross_item(
    ctx: &CrossContext,
    item: &mut FlexCrossItemInput,
    measure: &mut impl FnMut(LayoutInput) -> f32,
) {
    record_candidate_call();
    let dir = ctx.dir;
    let padding_border_sum = (item.padding + item.border).cross_axis_sum(dir);
    if line_cross_size_is_known(ctx) && is_stretched(ctx, item) && !participates_in_baseline(ctx, item) {
        return;
    }
    let child_available_main = (ctx.container_size.main(dir) - item.margin.main_axis_sum(dir)).max(0.0).into();
    let transferred_min_cross = item.min_size.maybe_apply_aspect_ratio(item.aspect_ratio).cross(dir);
    let transferred_max_cross = item.max_size.maybe_apply_aspect_ratio(item.aspect_ratio).cross(dir);
    let mut child_cross =
        item.size.cross(dir).maybe_clamp(transferred_min_cross, transferred_max_cross).maybe_max(padding_border_sum);
    let child_available_cross = ctx
        .available_space
        .cross(dir)
        .map_definite_value(|val| (divided_cross_space(ctx, val) - item.margin.cross_axis_sum(dir)).max(0.0))
        .maybe_clamp(transferred_min_cross, transferred_max_cross)
        .maybe_max(padding_border_sum);
    let cross_stretch_size = ctx
        .node_inner_size
        .cross(dir)
        .map(|val| divided_cross_space(ctx, val))
        .maybe_sub(item.margin.cross_axis_sum(dir))
        .maybe_max(0.0);
    let child_available_cross =
        match resolve_cross_keyword(item.cross_size_style, cross_stretch_size, ctx.node_inner_size.cross(dir)) {
            Some(SizingKeywordResolution::Measure(available)) => available,
            Some(SizingKeywordResolution::Exact(size)) => {
                child_cross = Some(size)
                    .maybe_clamp(item.min_size.cross(dir), item.max_size.cross(dir))
                    .maybe_max(padding_border_sum);
                child_available_cross
            }
            _ => child_available_cross,
        };
    let child_inner_cross = child_cross.unwrap_or_else(|| {
        let known_dimensions = Size {
            width: if dir.is_row() { item.target_size.width.into() } else { child_cross },
            height: if dir.is_row() { child_cross } else { item.target_size.height.into() },
        };
        let input = LayoutInput {
            run_mode: RunMode::ComputeSize,
            sizing_mode: SizingMode::ContentSize,
            axis: dir.cross_axis().into(),
            known_dimensions,
            known_dimensions_are_definite: known_dimension_definiteness(ctx, item),
            parent_size: ctx.node_inner_size,
            available_space: Size {
                width: if dir.is_row() { child_available_main } else { child_available_cross },
                height: if dir.is_row() { child_available_cross } else { child_available_main },
            },
            vertical_margins_are_collapsible: Line::FALSE,
        };
        measure(input).maybe_clamp(transferred_min_cross, transferred_max_cross).max(padding_border_sum)
    });
    let child_outer_cross = child_inner_cross + item.margin.cross_axis_sum(dir);
    item.hypothetical_inner_size.set_cross(dir, child_inner_cross);
    item.hypothetical_outer_size.set_cross(dir, child_outer_cross);
}

/// Resolve one line's item baselines using prepared baseline measurements.
pub(crate) fn solve_line_baselines(
    ctx: &CrossContext,
    items: &mut [FlexCrossItemInput],
    measure: &mut impl FnMut(usize, LayoutInput) -> (f32, Option<f32>),
) {
    if !ctx.dir.is_row() {
        return;
    }
    let participant_count = items.iter().filter(|item| participates_in_baseline(ctx, item)).count();
    if participant_count <= 1 {
        return;
    }
    for (index, item) in items.iter_mut().enumerate() {
        if !participates_in_baseline(ctx, item) {
            continue;
        }
        let known_dimensions =
            Size { width: item.target_size.width.into(), height: item.hypothetical_inner_size.height.into() };
        let input = LayoutInput {
            run_mode: RunMode::PerformLayout,
            sizing_mode: SizingMode::ContentSize,
            axis: RequestedAxis::Both,
            known_dimensions,
            known_dimensions_are_definite: known_dimension_definiteness(ctx, item),
            parent_size: ctx.node_inner_size,
            available_space: Size {
                width: ctx.container_size.width.into(),
                height: ctx.available_space.height.maybe_set(ctx.node_size.height),
            }
            .maybe_sub(item.margin.sum_axes())
            .maybe_max(Size::ZERO),
            vertical_margins_are_collapsible: Line::FALSE,
        };
        let (height, first_baseline) = measure(index, input);
        let baseline = child_first_baseline(first_baseline, height, item.overflow.y).unwrap_or(height);
        item.baseline = baseline + item.margin.top;
    }
}

/// Resolve one line's item baselines using the item's own prepared values.
pub(crate) fn solve_line_baselines_prepared(ctx: &CrossContext, items: &mut [FlexCrossItemInput]) {
    record_candidate_call();
    if !ctx.dir.is_row() {
        return;
    }
    let participant_count = items.iter().filter(|item| participates_in_baseline(ctx, item)).count();
    if participant_count <= 1 {
        return;
    }
    for item in items.iter_mut() {
        if !participates_in_baseline(ctx, item) {
            continue;
        }
        let baseline = child_first_baseline(item.baseline_first, item.baseline_height, item.overflow.y)
            .unwrap_or(item.baseline_height);
        item.baseline = baseline + item.margin.top;
    }
}

/// Compute one line's cross size from prepared item hypothetical sizes/baselines.
pub(crate) fn solve_line_cross_size(ctx: &CrossContext, items: &[FlexCrossItemInput]) -> f32 {
    record_candidate_call();
    let dir = ctx.dir;
    if !ctx.is_wrap && ctx.node_size.cross(dir).is_some() {
        let cross_axis_padding_border = ctx.content_box_inset.cross_axis_sum(dir);
        let cross_min_size = ctx.min_size.cross(dir);
        let cross_max_size = ctx.max_size.cross(dir);
        return ctx
            .node_size
            .cross(dir)
            .maybe_clamp(cross_min_size, cross_max_size)
            .maybe_sub(cross_axis_padding_border)
            .maybe_max(0.0)
            .unwrap_or(0.0);
    }
    let max_baseline = items.iter().map(|item| item.baseline).fold(0.0, f32::max);
    let mut cross_size = items
        .iter()
        .map(|item| {
            if participates_in_baseline(ctx, item) {
                max_baseline - item.baseline + item.hypothetical_outer_size.cross(dir)
            } else {
                item.hypothetical_outer_size.cross(dir)
            }
        })
        .fold(0.0, f32::max);
    if !ctx.is_wrap {
        let cross_axis_padding_border = ctx.content_box_inset.cross_axis_sum(dir);
        let cross_min_size = ctx.min_size.cross(dir);
        let cross_max_size = ctx.max_size.cross(dir);
        cross_size = cross_size.maybe_clamp(
            cross_min_size.maybe_sub(cross_axis_padding_border),
            cross_max_size.maybe_sub(cross_axis_padding_border),
        );
    }
    cross_size
}

fn available_space_supported(space: AvailableSpace) -> bool {
    match space {
        AvailableSpace::Definite(value) => value.is_finite(),
        AvailableSpace::MinContent | AvailableSpace::MaxContent => true,
    }
}

fn rect_supported(rect: Rect<f32>) -> bool {
    rect.left.is_finite() && rect.right.is_finite() && rect.top.is_finite() && rect.bottom.is_finite()
}

fn option_size_supported(size: Size<Option<f32>>) -> bool {
    size.width.is_none_or(|value| value.is_finite()) && size.height.is_none_or(|value| value.is_finite())
}

fn item_supported(item: &FlexCrossItemInput) -> bool {
    item.target_size.width.is_finite()
        && item.target_size.height.is_finite()
        && option_size_supported(item.size)
        && option_size_supported(item.min_size)
        && option_size_supported(item.max_size)
        && item.aspect_ratio.is_none_or(|ratio| ratio.is_finite() && ratio > 0.0)
        && rect_supported(item.margin)
        && rect_supported(item.padding)
        && rect_supported(item.border)
        && item.hypothetical_inner_size.width.is_finite()
        && item.hypothetical_inner_size.height.is_finite()
        && item.hypothetical_outer_size.width.is_finite()
        && item.hypothetical_outer_size.height.is_finite()
        && item.measured_cross_size.is_finite()
        && item.baseline_height.is_finite()
        && item.baseline_first.is_none_or(|value| value.is_finite())
        && item.baseline.is_finite()
        && item.cross_size_style != CrossSizeStyle::UnsupportedCalc
}

fn input_supported(input: &FlexCrossContainerInput) -> bool {
    if input.lines.is_empty() || input.lines.iter().any(|line| line.items.is_empty()) {
        return false;
    }
    available_space_supported(input.available_space.width)
        && available_space_supported(input.available_space.height)
        && option_size_supported(input.node_size)
        && option_size_supported(input.min_size)
        && option_size_supported(input.max_size)
        && rect_supported(input.content_box_inset)
        && option_size_supported(input.node_inner_size)
        && input.container_size.width.is_finite()
        && input.container_size.height.is_finite()
        && input.gap_cross.is_finite()
        && input.lines.iter().all(|line| line.items.iter().all(item_supported))
}

/// Whether a public container input is in the candidate's prepared domain.
pub fn research_supported(input: &FlexCrossContainerInput) -> bool {
    input_supported(input)
}

struct PreparedTree {
    styles: Vec<crate::style::Style>,
    measurements: Vec<(f32, f32, Option<f32>)>, // cross, baseline height, first baseline
}

impl PreparedTree {
    fn index(node_id: NodeId) -> usize {
        usize::from(node_id)
    }
}

impl TraversePartialTree for PreparedTree {
    type ChildIter<'a>
        = core::iter::Empty<NodeId>
    where
        Self: 'a;

    fn child_ids(&self, _parent_node_id: NodeId) -> Self::ChildIter<'_> {
        core::iter::empty()
    }

    fn child_count(&self, _parent_node_id: NodeId) -> usize {
        0
    }

    fn get_child_id(&self, _parent_node_id: NodeId, _child_index: usize) -> NodeId {
        panic!("prepared research tree has no children")
    }
}

impl LayoutPartialTree for PreparedTree {
    type CoreContainerStyle<'a>
        = &'a crate::style::Style
    where
        Self: 'a;
    type CustomIdent = DefaultCheapStr;

    fn get_core_container_style(&self, node_id: NodeId) -> Self::CoreContainerStyle<'_> {
        &self.styles[Self::index(node_id)]
    }

    fn set_unrounded_layout(&mut self, _node_id: NodeId, _layout: &crate::tree::Layout) {}

    fn compute_child_layout(&mut self, node_id: NodeId, inputs: LayoutInput) -> LayoutOutput {
        let (measured_cross, baseline_height, baseline_first) = self.measurements[Self::index(node_id)];
        let mut output = LayoutOutput::DEFAULT;
        if inputs.run_mode == RunMode::ComputeSize {
            output.size = Size { width: measured_cross, height: measured_cross };
        } else {
            output.size = Size { width: 0.0, height: baseline_height };
            output.baselines = Baselines { first: baseline_first, last: None };
        }
        output
    }
}

impl LayoutFlexboxContainer for PreparedTree {
    type FlexboxContainerStyle<'a>
        = &'a crate::style::Style
    where
        Self: 'a;
    type FlexboxItemStyle<'a>
        = &'a crate::style::Style
    where
        Self: 'a;

    fn get_flexbox_container_style(&self, node_id: NodeId) -> Self::FlexboxContainerStyle<'_> {
        &self.styles[Self::index(node_id)]
    }

    fn get_flexbox_child_style(&self, child_node_id: NodeId) -> Self::FlexboxItemStyle<'_> {
        &self.styles[Self::index(child_node_id)]
    }
}

fn size_with_main<T: Copy + Default>(dir: FlexDirection, main: T) -> Size<T> {
    if dir.is_row() { Size { width: main, height: T::default() } } else { Size { width: T::default(), height: main } }
}

fn constants_from_input(input: &FlexCrossContainerInput) -> AlgoConstants {
    let dir = input.dir;
    AlgoConstants {
        dir,
        layout_direction: Direction::Ltr,
        is_row: dir.is_row(),
        is_column: dir.is_column(),
        is_wrap: input.is_wrap,
        is_wrap_reverse: false,
        #[cfg(feature = "flexbox_balance")]
        is_balance: false,
        #[cfg(feature = "flexbox_balance")]
        line_count: input.line_count,
        min_size: input.min_size,
        max_size: input.max_size,
        border: Rect::ZERO,
        content_box_inset: input.content_box_inset,
        padding_box_inset: Rect::ZERO,
        #[cfg(feature = "content_size")]
        padding: Rect::ZERO,
        scrollbar_gutter: Point::ZERO,
        #[cfg(feature = "content_size")]
        is_scroll_container: false,
        gap: size_with_main(dir, input.gap_cross),
        align_items: AlignItems::NORMAL,
        align_content: AlignContent::NORMAL,
        justify_content: JustifyContent::NORMAL,
        node_outer_size: Size::NONE,
        node_inner_size: input.node_inner_size,
        known_main_size_is_definite: true,
        known_cross_size_is_definite: true,
        has_definite_main_size: input.has_definite_main_size,
        has_definite_cross_size: input.has_definite_cross_size,
        container_size: input.container_size,
        inner_container_size: input.container_size,
    }
}

fn dimension_from_cross_style(style: CrossSizeStyle) -> Dimension {
    match style {
        CrossSizeStyle::Other => Dimension::length(0.0),
        CrossSizeStyle::Auto | CrossSizeStyle::UnsupportedCalc => Dimension::auto(),
        CrossSizeStyle::Stretch => Dimension::stretch(),
        CrossSizeStyle::MinContent => Dimension::min_content(),
        CrossSizeStyle::MaxContent => Dimension::max_content(),
        CrossSizeStyle::FitContentPx(value) => Dimension::fit_content_px(value),
        CrossSizeStyle::FitContentPercent(value) => Dimension::fit_content_percent(value),
        CrossSizeStyle::FitContentKeyword => Dimension::fit_content(),
    }
}

fn flex_item_from_input(input: &FlexCrossItemInput, index: usize, dir: FlexDirection) -> FlexItem {
    let mut size_style = Size { width: Dimension::auto(), height: Dimension::auto() };
    size_style.set_cross(dir, dimension_from_cross_style(input.cross_size_style));
    FlexItem {
        node: NodeId::new(index as u64),
        order: index as u32,
        size: input.size,
        size_style,
        min_size: input.min_size,
        max_size: input.max_size,
        aspect_ratio: input.aspect_ratio,
        align_self: input.align_self,
        overflow: input.overflow,
        contain: Contain::NONE,
        scrollbar_width: 0.0,
        flex_shrink: 1.0,
        flex_grow: 0.0,
        flex_basis_is_definite: input.flex_basis_is_definite,
        resolved_minimum_main_size: 0.0,
        relative_inset: Size::ZERO,
        margin: input.margin,
        margin_is_auto: input.margin_is_auto,
        padding: input.padding,
        border: input.border,
        flex_basis: 0.0,
        inner_flex_basis: 0.0,
        violation: 0.0,
        frozen: false,
        content_flex_fraction: 0.0,
        hypothetical_inner_size: input.hypothetical_inner_size,
        hypothetical_outer_size: input.hypothetical_outer_size,
        target_size: input.target_size,
        outer_target_size: Size::ZERO,
        baseline: input.baseline,
        offset_main: 0.0,
        offset_cross: 0.0,
        oof_candidates: OofCandidates::NONE,
    }
}

fn output_from_lines(lines: &[FlexLine<'_>]) -> FlexCrossOutput {
    FlexCrossOutput {
        lines: lines
            .iter()
            .map(|line| FlexCrossLineOutput {
                items: line
                    .items
                    .iter()
                    .map(|item| FlexCrossItemOutput {
                        hypothetical_inner: item.hypothetical_inner_size,
                        hypothetical_outer: item.hypothetical_outer_size,
                        baseline: item.baseline,
                    })
                    .collect(),
                cross_size: line.cross_size,
            })
            .collect(),
    }
}

/// Run the actual stock cross stages on one public input using prepared
/// measurements supplied through a minimal `LayoutFlexboxContainer`.
pub fn solve_container_stock(input: &FlexCrossContainerInput) -> FlexCrossOutput {
    if input.lines.is_empty() {
        return FlexCrossOutput { lines: Vec::new() };
    }
    let _guard = StockReferenceGuard::enter();
    let constants = constants_from_input(input);
    let dir = input.dir;
    let total_items: usize = input.lines.iter().map(|line| line.items.len()).sum();
    let mut items: Vec<FlexItem> = Vec::with_capacity(total_items);
    let mut styles = Vec::with_capacity(total_items);
    let mut measurements = Vec::with_capacity(total_items);
    for line in &input.lines {
        for item in &line.items {
            let index = items.len();
            items.push(flex_item_from_input(item, index, dir));
            styles.push(crate::style::Style::default());
            measurements.push((item.measured_cross_size, item.baseline_height, item.baseline_first));
        }
    }
    let mut tree = PreparedTree { styles, measurements };
    let mut rest = items.as_mut_slice();
    let mut lines = Vec::with_capacity(input.lines.len());
    for line in &input.lines {
        let (line_items, remainder) = rest.split_at_mut(line.items.len());
        lines.push(FlexLine { items: line_items, cross_size: 0.0, offset_cross: 0.0 });
        rest = remainder;
    }
    for line in lines.iter_mut() {
        super::determine_hypothetical_cross_size(&mut tree, line, &constants, input.node_size, input.available_space);
    }
    super::calculate_children_base_lines(&mut tree, input.node_size, input.available_space, &mut lines, &constants);
    super::calculate_cross_size(&mut lines, input.node_size, &constants);
    let _ = dir;
    output_from_lines(&lines)
}

fn solve_line_candidate_into(ctx: &CrossContext, line: &mut FlexCrossLineInput, line_output: &mut FlexCrossLineOutput) {
    for item in line.items.iter_mut() {
        let measured = item.measured_cross_size;
        let mut measure = |_input: LayoutInput| measured;
        solve_hypothetical_cross_item(ctx, item, &mut measure);
    }
    solve_line_baselines_prepared(ctx, &mut line.items);
    line_output.cross_size = solve_line_cross_size(ctx, &line.items);
    for (item, item_output) in line.items.iter().zip(line_output.items.iter_mut()) {
        *item_output = FlexCrossItemOutput {
            hypothetical_inner: item.hypothetical_inner_size,
            hypothetical_outer: item.hypothetical_outer_size,
            baseline: item.baseline,
        };
    }
}

fn solve_line_candidate(ctx: &CrossContext, line: &mut FlexCrossLineInput) -> FlexCrossLineOutput {
    let mut line_output = FlexCrossLineOutput {
        items: vec![
            FlexCrossItemOutput {
                hypothetical_inner: Size::ZERO,
                hypothetical_outer: Size::ZERO,
                baseline: 0.0,
            };
            line.items.len()
        ],
        cross_size: 0.0,
    };
    solve_line_candidate_into(ctx, line, &mut line_output);
    line_output
}

fn solve_container_candidate_in_place(
    ctx: &CrossContext,
    lines: &mut [FlexCrossLineInput],
    output: &mut FlexCrossOutput,
) {
    for (line, line_output) in lines.iter_mut().zip(output.lines.iter_mut()) {
        solve_line_candidate_into(ctx, line, line_output);
    }
}

/// Run the candidate solver on one public container input, returning `None`
/// when the input is outside the prepared domain.
pub fn solve_container_research(input: &FlexCrossContainerInput) -> Option<FlexCrossOutput> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let ctx = context_from_input(input);
    let mut lines = input.lines.clone();
    let mut output = FlexCrossOutput {
        lines: input
            .lines
            .iter()
            .map(|line| FlexCrossLineOutput {
                items: vec![
                    FlexCrossItemOutput {
                        hypothetical_inner: Size::ZERO,
                        hypothetical_outer: Size::ZERO,
                        baseline: 0.0,
                    };
                    line.items.len()
                ],
                cross_size: 0.0,
            })
            .collect(),
    };
    solve_container_candidate_in_place(&ctx, &mut lines, &mut output);
    Some(output)
}

/// Within-container CPU parallel formulation: lines are independent, so each
/// line is solved on a worker thread. Measured as a dead end (thread setup
/// dominates the per-line reduction work).
pub fn solve_container_research_line_parallel(
    input: &FlexCrossContainerInput,
    threads: usize,
) -> Option<FlexCrossOutput> {
    if !input_supported(input) {
        return None;
    }
    let threads = threads.max(1).min(input.lines.len());
    if threads <= 1 || input.lines.len() <= 1 {
        return solve_container_research(input);
    }
    let ctx = context_from_input(input);
    let chunk_size = input.lines.len().div_ceil(threads);
    let chunk_outputs: Vec<Vec<FlexCrossLineOutput>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .lines
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|line| {
                            let mut line = line.clone();
                            solve_line_candidate(&ctx, &mut line)
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("line worker panicked")).collect()
    });
    Some(FlexCrossOutput { lines: chunk_outputs.into_iter().flatten().collect() })
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_container_dispatch(input: &FlexCrossContainerInput) -> FlexCrossOutput {
    solve_container_research(input).unwrap_or_else(|| solve_container_stock(input))
}

/// Run the stock stage over a batch of containers.
pub fn solve_batch_stock(inputs: &[FlexCrossContainerInput]) -> Vec<FlexCrossOutput> {
    inputs.iter().map(solve_container_stock).collect()
}

/// Run the candidate solver over a batch of containers.
pub fn solve_batch_research(inputs: &[FlexCrossContainerInput]) -> Vec<Option<FlexCrossOutput>> {
    inputs.iter().map(solve_container_research).collect()
}

/// Run the research dispatch path over a batch sequentially.
pub fn solve_batch_dispatch(inputs: &[FlexCrossContainerInput]) -> Vec<FlexCrossOutput> {
    inputs.iter().map(solve_container_dispatch).collect()
}

/// Run the research dispatch path over a batch using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[FlexCrossContainerInput], threads: usize) -> Vec<FlexCrossOutput> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1).min(inputs.len());
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<FlexCrossOutput>> = vec![None; inputs.len()];
    std::thread::scope(|scope| {
        for (input_chunk, output_chunk) in inputs.chunks(chunk_size).zip(results.chunks_mut(chunk_size)) {
            scope.spawn(move || {
                for (input, slot) in input_chunk.iter().zip(output_chunk.iter_mut()) {
                    *slot = Some(solve_container_dispatch(input));
                }
            });
        }
    });
    results.into_iter().map(|result| result.expect("parallel solve fills every result slot")).collect()
}

/// Extract scalar fields for the GPU kernels, or `None` outside the prepared domain.
#[allow(dead_code)]
pub(crate) fn gpu_fields(
    input: &FlexCrossContainerInput,
) -> Option<(Vec<GpuFlexCrossLineFields>, Vec<GpuFlexCrossItemFields>)> {
    if !input_supported(input) {
        return None;
    }
    let ctx = context_from_input(input);
    let dir = input.dir;
    let line_known = line_cross_size_is_known(&ctx);
    let mut line_fields = Vec::with_capacity(input.lines.len());
    let mut item_fields = Vec::new();
    for line in &input.lines {
        let participant_count = line.items.iter().filter(|item| participates_in_baseline(&ctx, item)).count();
        let min_cross = input.min_size.cross(dir);
        let max_cross = input.max_size.cross(dir);
        line_fields.push(GpuFlexCrossLineFields {
            line_known_cross: if line_known { 1.0 } else { 0.0 },
            wrap: if input.is_wrap { 1.0 } else { 0.0 },
            is_row: if dir.is_row() { 1.0 } else { 0.0 },
            node_cross: input.node_size.cross(dir).unwrap_or(0.0),
            has_min_cross: if min_cross.is_some() { 1.0 } else { 0.0 },
            min_cross: min_cross.unwrap_or(0.0),
            has_max_cross: if max_cross.is_some() { 1.0 } else { 0.0 },
            max_cross: max_cross.unwrap_or(0.0),
            padding_border_cross: input.content_box_inset.cross_axis_sum(dir),
            participant_count: participant_count as f32,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        for item in &line.items {
            let skip = line_known && is_stretched(&ctx, item) && !participates_in_baseline(&ctx, item);
            let pbs = (item.padding + item.border).cross_axis_sum(dir);
            let tmin = item.min_size.maybe_apply_aspect_ratio(item.aspect_ratio).cross(dir);
            let tmax = item.max_size.maybe_apply_aspect_ratio(item.aspect_ratio).cross(dir);
            let mut definite = item.size.cross(dir).maybe_clamp(tmin, tmax).maybe_max(pbs);
            // Resolve sizing keywords on the CPU packing side to a definite
            // value; measurement keywords select the prepared measurement.
            let cross_stretch_size = ctx
                .node_inner_size
                .cross(dir)
                .map(|val| divided_cross_space(&ctx, val))
                .maybe_sub(item.margin.cross_axis_sum(dir))
                .maybe_max(0.0);
            match resolve_cross_keyword(item.cross_size_style, cross_stretch_size, ctx.node_inner_size.cross(dir)) {
                Some(SizingKeywordResolution::Exact(size)) => {
                    definite =
                        Some(size).maybe_clamp(item.min_size.cross(dir), item.max_size.cross(dir)).maybe_max(pbs);
                }
                Some(SizingKeywordResolution::Measure(_)) | None => {}
            }
            let may_measure = !skip && definite.is_none();
            let baseline_measure = child_first_baseline(item.baseline_first, item.baseline_height, item.overflow.y)
                .unwrap_or(item.baseline_height);
            item_fields.push(GpuFlexCrossItemFields {
                skip: if skip { 1.0 } else { 0.0 },
                may_measure: if may_measure { 1.0 } else { 0.0 },
                definite_inner: definite.unwrap_or(0.0),
                measured_cross: item.measured_cross_size,
                has_tmin: if tmin.is_some() { 1.0 } else { 0.0 },
                tmin: tmin.unwrap_or(0.0),
                has_tmax: if tmax.is_some() { 1.0 } else { 0.0 },
                tmax: tmax.unwrap_or(0.0),
                padding_border_cross: pbs,
                margin_cross: item.margin.cross_axis_sum(dir),
                initial_inner_cross: item.hypothetical_inner_size.cross(dir),
                initial_outer_cross: item.hypothetical_outer_size.cross(dir),
                participates: if participates_in_baseline(&ctx, item) { 1.0 } else { 0.0 },
                baseline_measure,
                margin_top: item.margin.top,
                _pad: 0.0,
            });
        }
    }
    Some((line_fields, item_fields))
}

struct PreparedContainer {
    input: FlexCrossContainerInput,
    supported: bool,
    output: FlexCrossOutput,
    // Prepared stock core.
    constants: AlgoConstants,
    stock_tree: PreparedTree,
    base_items: Vec<FlexCrossItemInput>,
    stock_items: Vec<FlexItem>,
    line_counts: Vec<usize>,
    // Prepared candidate core.
    ctx: CrossContext,
    base_lines: Vec<FlexCrossLineInput>,
    work_lines: Vec<FlexCrossLineInput>,
}

impl PreparedContainer {
    fn new(input: &&FlexCrossContainerInput) -> Self {
        let input = (*input).clone();
        let supported = research_supported(&input);
        let constants = constants_from_input(&input);
        let ctx = context_from_input(&input);
        let total_items: usize = input.lines.iter().map(|line| line.items.len()).sum();
        let mut stock_items = Vec::with_capacity(total_items);
        let mut styles = Vec::with_capacity(total_items);
        let mut measurements = Vec::with_capacity(total_items);
        let mut base_items = Vec::with_capacity(total_items);
        for line in &input.lines {
            for item in &line.items {
                let index = stock_items.len();
                stock_items.push(flex_item_from_input(item, index, input.dir));
                styles.push(crate::style::Style::default());
                measurements.push((item.measured_cross_size, item.baseline_height, item.baseline_first));
                base_items.push(*item);
            }
        }
        let line_counts = input.lines.iter().map(|line| line.items.len()).collect();
        let output = FlexCrossOutput {
            lines: input
                .lines
                .iter()
                .map(|line| FlexCrossLineOutput {
                    items: vec![
                        FlexCrossItemOutput {
                            hypothetical_inner: Size::ZERO,
                            hypothetical_outer: Size::ZERO,
                            baseline: 0.0,
                        };
                        line.items.len()
                    ],
                    cross_size: 0.0,
                })
                .collect(),
        };
        let base_lines = input.lines.clone();
        let work_lines = input.lines.clone();
        Self {
            input,
            supported,
            output,
            constants,
            stock_tree: PreparedTree { styles, measurements },
            base_items,
            stock_items,
            line_counts,
            ctx,
            base_lines,
            work_lines,
        }
    }

    fn reset_stock(&mut self) {
        for (item, base) in self.stock_items.iter_mut().zip(self.base_items.iter()) {
            item.hypothetical_inner_size = base.hypothetical_inner_size;
            item.hypothetical_outer_size = base.hypothetical_outer_size;
            item.baseline = base.baseline;
        }
    }

    fn solve_stock(&mut self) {
        if self.input.lines.is_empty() {
            self.output.lines.clear();
            return;
        }
        let _guard = StockReferenceGuard::enter();
        let mut rest = self.stock_items.as_mut_slice();
        let mut lines = Vec::with_capacity(self.line_counts.len());
        for &count in &self.line_counts {
            let (line_items, remainder) = rest.split_at_mut(count);
            lines.push(FlexLine { items: line_items, cross_size: 0.0, offset_cross: 0.0 });
            rest = remainder;
        }
        for line in lines.iter_mut() {
            super::determine_hypothetical_cross_size(
                &mut self.stock_tree,
                line,
                &self.constants,
                self.input.node_size,
                self.input.available_space,
            );
        }
        super::calculate_children_base_lines(
            &mut self.stock_tree,
            self.input.node_size,
            self.input.available_space,
            &mut lines,
            &self.constants,
        );
        super::calculate_cross_size(&mut lines, self.input.node_size, &self.constants);
        for (line, output_line) in lines.iter().zip(self.output.lines.iter_mut()) {
            output_line.cross_size = line.cross_size;
            for (item, output_item) in line.items.iter().zip(output_line.items.iter_mut()) {
                *output_item = FlexCrossItemOutput {
                    hypothetical_inner: item.hypothetical_inner_size,
                    hypothetical_outer: item.hypothetical_outer_size,
                    baseline: item.baseline,
                };
            }
        }
    }

    fn reset_research(&mut self) {
        for (work, base) in self.work_lines.iter_mut().zip(self.base_lines.iter()) {
            for (item, base_item) in work.items.iter_mut().zip(base.items.iter()) {
                *item = *base_item;
            }
        }
    }

    fn solve_research(&mut self) {
        if self.input.lines.is_empty() {
            self.output.lines.clear();
            return;
        }
        if !self.supported {
            self.solve_stock();
            return;
        }
        solve_container_candidate_in_place(&self.ctx, &mut self.work_lines, &mut self.output);
    }
}

/// Prebuilt batch of prepared cross-size containers for measuring solver
/// cores without input conversion or per-call allocations.
pub struct PreparedFlexCrossBatch {
    containers: Vec<PreparedContainer>,
    supported_containers: usize,
    total_items: usize,
}

impl PreparedFlexCrossBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[FlexCrossContainerInput]) -> Self {
        let mut supported_containers = 0usize;
        let mut total_items = 0usize;
        let containers: Vec<_> = inputs
            .iter()
            .map(|input| {
                if research_supported(input) {
                    supported_containers += 1;
                }
                total_items += input.lines.iter().map(|line| line.items.len()).sum::<usize>();
                PreparedContainer::new(&input)
            })
            .collect();
        Self { containers, supported_containers, total_items }
    }

    /// Number of prepared containers.
    pub fn len(&self) -> usize {
        self.containers.len()
    }

    /// Whether the batch contains no containers.
    pub fn is_empty(&self) -> bool {
        self.containers.is_empty()
    }

    /// Number of prepared items.
    pub fn item_count(&self) -> usize {
        self.total_items
    }

    /// Number of containers supported by the candidate.
    pub fn supported_count(&self) -> usize {
        self.supported_containers
    }

    /// Reset outputs and prepared inputs.
    pub fn reset(&mut self) {
        for container in self.containers.iter_mut() {
            container.reset_stock();
            container.reset_research();
            for line in container.output.lines.iter_mut() {
                line.cross_size = 0.0;
                for item in line.items.iter_mut() {
                    *item = FlexCrossItemOutput {
                        hypothetical_inner: Size::ZERO,
                        hypothetical_outer: Size::ZERO,
                        baseline: 0.0,
                    };
                }
            }
        }
    }

    /// Solve every container with the stock implementation.
    pub fn solve_stock(&mut self) {
        for container in self.containers.iter_mut() {
            container.solve_stock();
        }
    }

    /// Solve every container with the research dispatch path.
    pub fn solve_research(&mut self) {
        for container in self.containers.iter_mut() {
            container.solve_research();
        }
    }

    /// Collect the observable outputs of every container.
    pub fn outputs(&self) -> Vec<FlexCrossOutput> {
        self.containers.iter().map(|container| container.output.clone()).collect()
    }
}

fn internal_supported(ctx: &CrossContext, item: &FlexCrossItemInput) -> bool {
    input_supported(&FlexCrossContainerInput {
        dir: ctx.dir,
        is_wrap: ctx.is_wrap,
        line_count: ctx.line_count,
        gap_cross: ctx.gap_cross,
        node_size: ctx.node_size,
        min_size: ctx.min_size,
        max_size: ctx.max_size,
        content_box_inset: ctx.content_box_inset,
        node_inner_size: ctx.node_inner_size,
        container_size: ctx.container_size,
        available_space: ctx.available_space,
        has_definite_main_size: ctx.has_definite_main_size,
        has_definite_cross_size: ctx.has_definite_cross_size,
        lines: vec![FlexCrossLineInput { items: vec![*item] }],
    })
}

/// Candidate hook for `determine_hypothetical_cross_size` on one line.
pub(super) fn try_solve_hypothetical_line(
    tree: &mut impl LayoutFlexboxContainer,
    line: &mut FlexLine<'_>,
    constants: &AlgoConstants,
    node_size: Size<Option<f32>>,
    available_space: Size<AvailableSpace>,
) -> bool {
    let ctx = context_from_constants(constants, node_size, available_space);
    let mut prepared: Vec<FlexCrossItemInput> =
        line.items.iter().map(|item| prepared_item_from_flex_item(item, ctx.dir)).collect();
    if prepared.iter().any(|item| !internal_supported(&ctx, item)) {
        return false;
    }
    for (index, item) in prepared.iter_mut().enumerate() {
        let node = line.items[index].node;
        let mut measure =
            |input: LayoutInput| tree.compute_child_layout(node, input).size.get_abs(constants.dir.cross_axis());
        solve_hypothetical_cross_item(&ctx, item, &mut measure);
    }
    for (child, item) in line.items.iter_mut().zip(prepared.iter()) {
        child.hypothetical_inner_size.set_cross(ctx.dir, item.hypothetical_inner_size.cross(ctx.dir));
        child.hypothetical_outer_size.set_cross(ctx.dir, item.hypothetical_outer_size.cross(ctx.dir));
    }
    true
}

/// Candidate hook for `calculate_children_base_lines`.
pub(super) fn try_solve_baselines(
    tree: &mut impl LayoutFlexboxContainer,
    node_size: Size<Option<f32>>,
    available_space: Size<AvailableSpace>,
    flex_lines: &mut [FlexLine<'_>],
    constants: &AlgoConstants,
) -> bool {
    let ctx = context_from_constants(constants, node_size, available_space);
    for line in flex_lines.iter() {
        let prepared: Vec<FlexCrossItemInput> =
            line.items.iter().map(|item| prepared_item_from_flex_item(item, ctx.dir)).collect();
        if prepared.iter().any(|item| !internal_supported(&ctx, item)) {
            return false;
        }
    }
    for line in flex_lines.iter_mut() {
        let mut prepared: Vec<FlexCrossItemInput> =
            line.items.iter().map(|item| prepared_item_from_flex_item(item, ctx.dir)).collect();
        let nodes: Vec<NodeId> = line.items.iter().map(|item| item.node).collect();
        let mut measure = |index: usize, input: LayoutInput| {
            let output = tree.compute_child_layout(nodes[index], input);
            (output.size.height, output.baselines.first)
        };
        solve_line_baselines(&ctx, &mut prepared, &mut measure);
        for (child, item) in line.items.iter_mut().zip(prepared.iter()) {
            child.baseline = item.baseline;
        }
    }
    true
}

/// Candidate hook for `calculate_cross_size`.
pub(super) fn try_solve_line_cross_sizes(
    flex_lines: &mut [FlexLine<'_>],
    node_size: Size<Option<f32>>,
    constants: &AlgoConstants,
) -> bool {
    let ctx = context_from_constants(constants, node_size, Size::MAX_CONTENT);
    if flex_lines.is_empty() || flex_lines.iter().any(|line| line.items.is_empty()) {
        return false;
    }
    let supported = constants.content_box_inset.left.is_finite()
        && constants.content_box_inset.right.is_finite()
        && constants.content_box_inset.top.is_finite()
        && constants.content_box_inset.bottom.is_finite()
        && option_size_supported(constants.min_size)
        && option_size_supported(constants.max_size)
        && option_size_supported(node_size);
    if !supported {
        return false;
    }
    let mut prepared: Vec<Vec<FlexCrossItemInput>> = Vec::with_capacity(flex_lines.len());
    for line in flex_lines.iter() {
        let items: Vec<FlexCrossItemInput> =
            line.items.iter().map(|item| prepared_item_from_flex_item(item, ctx.dir)).collect();
        if items.iter().any(|item| !item_supported(item)) {
            return false;
        }
        prepared.push(items);
    }
    for (line, items) in flex_lines.iter_mut().zip(prepared.iter()) {
        line.cross_size = solve_line_cross_size(&ctx, items);
    }
    true
}
