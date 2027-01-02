//! Research harness for CSS Flexbox §9.2 flex base sizes and hypothetical
//! main sizes (`determine_flex_base_size`) on the fully-definite prepared
//! domain: a definite used flex basis and a definite style minimum main size,
//! so no child measurement is required. Items outside this domain fall back to
//! the stock resolution path.

use super::{AlgoConstants, FlexItem};
use crate::compute::common::sizing_keyword::{SizingKeywordResolution, resolve_sizing_keyword};
use crate::geometry::{Point, Rect, Size};
use crate::style::{AlignSelf, AvailableSpace, FlexDirection, FlexboxItemStyle, Overflow};
use crate::style_helpers::{TaffyMaxContent, TaffyMinContent};
use crate::tree::{LayoutFlexboxContainer, LayoutPartialTreeExt};
use crate::util::{MaybeMath, MaybeResolve};
use std::cell::{Cell, RefCell};
use std::vec::Vec;

/// How an item's used flex basis was resolved before the pure base-size stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum FlexBasisPrepared {
    /// The used flex basis is definite (branch A or a resolved sizing keyword).
    Definite(f32),
    /// The item must be measured under the given sizing-keyword constraint
    /// (or under max-content when `None`).
    Measure(Option<AvailableSpace>),
}

/// Container-side inputs for resolving one flex item's base size.
#[derive(Clone, Copy, Debug)]
pub(super) struct FlexBaseContainerSizing {
    pub(super) dir: FlexDirection,
    pub(super) available_space: Size<AvailableSpace>,
    pub(super) cross_axis_parent_size: Option<f32>,
    pub(super) has_definite_cross_size: bool,
    pub(super) is_wrap: bool,
    pub(super) line_count: Option<u16>,
    pub(super) gap_cross: f32,
}

/// Item-side inputs for resolving one flex item's base size.
#[derive(Clone, Copy, Debug)]
pub(super) struct FlexBaseItemSizing {
    pub(super) size: Size<Option<f32>>,
    pub(super) min_size: Size<Option<f32>>,
    pub(super) max_size: Size<Option<f32>>,
    pub(super) aspect_ratio: Option<f32>,
    pub(super) align_self: AlignSelf,
    pub(super) overflow: Point<Overflow>,
    pub(super) margin: Rect<f32>,
    pub(super) margin_is_auto: Rect<bool>,
    pub(super) padding: Rect<f32>,
    pub(super) border: Rect<f32>,
    pub(super) flex_basis: FlexBasisPrepared,
}

/// Which child measurement the base-size stage needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlexMeasureKind {
    MaxContentMain,
    MinContentMain,
}

/// Observable outputs of resolving one flex item's base size.
#[derive(Clone, Copy, Debug)]
pub(super) struct FlexBaseInternalOutput {
    pub(super) flex_basis: f32,
    pub(super) inner_flex_basis: f32,
    pub(super) flex_basis_is_definite: bool,
    pub(super) resolved_minimum_main_size: f32,
    pub(super) hypothetical_inner_main: f32,
    pub(super) hypothetical_outer_main: f32,
}

fn divided_cross_space(container: &FlexBaseContainerSizing, cross_available_space: f32) -> f32 {
    #[cfg(feature = "flexbox_balance")]
    if let Some(line_count) = container.line_count {
        if line_count > 1 {
            let line_count = line_count as f32;
            return (cross_available_space - (line_count - 1.0) * container.gap_cross) / line_count;
        }
    }
    let _ = container;
    cross_available_space
}

/// Resolve one flex item's base size and hypothetical main size from prepared
/// style/container inputs, requesting child measurements only on branches that
/// need them.
pub(super) fn resolve_flex_base_item(
    container: &FlexBaseContainerSizing,
    item: &FlexBaseItemSizing,
    measure: &mut impl FnMut(FlexMeasureKind, Size<Option<f32>>, Size<Option<f32>>, Size<AvailableSpace>) -> f32,
) -> FlexBaseInternalOutput {
    let dir = container.dir;
    let cross_axis_parent_size = container.cross_axis_parent_size;
    let child_parent_size = Size::from_cross(dir, cross_axis_parent_size);

    let transferred_min_size = item.min_size.maybe_apply_aspect_ratio(item.aspect_ratio);
    let transferred_max_size = item.max_size.maybe_apply_aspect_ratio(item.aspect_ratio);
    let child_min_cross = transferred_min_size.cross(dir);
    let child_max_cross = transferred_max_size.cross(dir);

    let cross_axis_available_space: AvailableSpace = match container.available_space.cross(dir) {
        AvailableSpace::Definite(val) => AvailableSpace::Definite(
            (divided_cross_space(container, cross_axis_parent_size.unwrap_or(val)) - item.margin.cross_axis_sum(dir))
                .max(0.0)
                .maybe_clamp(child_min_cross, child_max_cross),
        ),
        AvailableSpace::MinContent => match child_min_cross {
            Some(min) => AvailableSpace::Definite(min),
            None => AvailableSpace::MinContent,
        },
        AvailableSpace::MaxContent => match child_max_cross {
            Some(max) => AvailableSpace::Definite(max),
            None => AvailableSpace::MaxContent,
        },
    };

    let mut child_cross_size_is_definite = item.size.cross(dir).is_some();
    let child_known_dimensions = {
        let mut ckd = item.size.with_main(dir, None);
        ckd.set_cross(
            dir,
            ckd.cross(dir).maybe_clamp(transferred_min_size.cross(dir), transferred_max_size.cross(dir)),
        );
        if item.align_self == AlignSelf::STRETCH
            && !item.margin_is_auto.cross_start(dir)
            && !item.margin_is_auto.cross_end(dir)
            && ckd.cross(dir).is_none()
        {
            ckd.set_cross(dir, cross_axis_available_space.into_option());
            child_cross_size_is_definite =
                !container.is_wrap && container.has_definite_cross_size && cross_axis_parent_size.is_some();
        }
        ckd
    };

    let (flex_basis, mut flex_basis_is_definite, keyword_main_available_space) = match item.flex_basis {
        FlexBasisPrepared::Definite(value) => (value, true, None),
        FlexBasisPrepared::Measure(available) => (0.0, false, available),
    };

    let mut flex_basis = if flex_basis_is_definite {
        flex_basis
    } else if child_cross_size_is_definite {
        if let (Some(ratio), Some(cross)) = (item.aspect_ratio, child_known_dimensions.cross(dir)) {
            flex_basis_is_definite = true;
            if dir.is_row() { cross * ratio } else { cross / ratio }
        } else {
            let child_available_space = Size::MAX_CONTENT
                .with_main(
                    dir,
                    keyword_main_available_space.unwrap_or(
                        if container.available_space.main(dir) == AvailableSpace::MinContent {
                            AvailableSpace::MinContent
                        } else {
                            AvailableSpace::MaxContent
                        },
                    ),
                )
                .with_cross(dir, cross_axis_available_space);
            measure(FlexMeasureKind::MaxContentMain, child_known_dimensions, child_parent_size, child_available_space)
        }
    } else {
        let child_available_space = Size::MAX_CONTENT
            .with_main(
                dir,
                keyword_main_available_space.unwrap_or(
                    if container.available_space.main(dir) == AvailableSpace::MinContent {
                        AvailableSpace::MinContent
                    } else {
                        AvailableSpace::MaxContent
                    },
                ),
            )
            .with_cross(dir, cross_axis_available_space);
        measure(FlexMeasureKind::MaxContentMain, child_known_dimensions, child_parent_size, child_available_space)
    };

    let padding_border_sum = item.padding.main_axis_sum(dir) + item.border.main_axis_sum(dir);
    flex_basis = flex_basis.max(padding_border_sum);
    let inner_flex_basis = flex_basis - padding_border_sum;

    let padding_border_axes_sums = (item.padding + item.border).sum_axes().map(Some);

    let style_min_main_size =
        item.min_size.or(item.overflow.map(Overflow::maybe_into_automatic_min_size).into()).main(dir);

    let resolved_minimum_main_size = style_min_main_size.unwrap_or_else(|| {
        let min_content_main_size = {
            let child_available_space = Size::MIN_CONTENT.with_cross(dir, cross_axis_available_space);
            measure(FlexMeasureKind::MinContentMain, child_known_dimensions, child_parent_size, child_available_space)
        };

        let clamped_min_content_size =
            min_content_main_size.maybe_min(item.size.main(dir)).maybe_min(transferred_max_size.main(dir));
        clamped_min_content_size.maybe_max(padding_border_axes_sums.main(dir))
    });

    let hypothetical_inner_min_main = resolved_minimum_main_size
        .maybe_max(transferred_min_size.main(dir))
        .maybe_max(padding_border_axes_sums.main(dir));
    let hypothetical_inner_size =
        flex_basis.maybe_clamp(Some(hypothetical_inner_min_main), transferred_max_size.main(dir));
    let hypothetical_outer_size = hypothetical_inner_size + item.margin.main_axis_sum(dir);

    FlexBaseInternalOutput {
        flex_basis,
        inner_flex_basis,
        flex_basis_is_definite,
        resolved_minimum_main_size,
        hypothetical_inner_main: hypothetical_inner_size,
        hypothetical_outer_main: hypothetical_outer_size,
    }
}

/// The prepared inputs for flex base-size resolution for one flex container.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexBaseContainerInput {
    /// The container's flex direction.
    pub dir: FlexDirection,
    /// The available space for sizing the container's items.
    pub available_space: Size<AvailableSpace>,
    /// The container's inner cross size, if definite.
    pub cross_axis_parent_size: Option<f32>,
    /// Whether the container's known cross size is definite.
    pub has_definite_cross_size: bool,
    /// Whether the container wraps.
    pub is_wrap: bool,
    /// The requested line count when `flex-line-count` divides cross space.
    pub line_count: Option<u16>,
    /// The container's cross-axis gap.
    pub gap_cross: f32,
    /// The items in document order (already excluding out-of-flow/hidden children).
    pub items: Vec<FlexBaseItemInput>,
}

/// How an item's used flex basis was resolved during style preparation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlexBasisInput {
    /// A definite used flex basis value (after box-sizing adjustment).
    Definite(f32),
    /// The item needs a content measurement under the given sizing keyword
    /// constraint (or max-content when `None`).
    Measure(Option<AvailableSpace>),
}

/// The prepared inputs for one flex item at the base-size stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexBaseItemInput {
    /// The resolved item size style.
    pub size: Size<Option<f32>>,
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
    /// The prepared used flex basis.
    pub flex_basis: FlexBasisInput,
    /// Prepared measurement used for the content/max-content branch.
    pub measured_max_content_main: f32,
    /// Prepared measurement used for the automatic min-content branch.
    pub measured_min_content_main: f32,
}

/// The observable outputs of resolving one flex item's base size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexBaseItemOutput {
    /// The resolved flex base size.
    pub flex_basis: f32,
    /// The flex base size minus padding and border.
    pub inner_flex_basis: f32,
    /// Whether the used flex basis was definite.
    pub flex_basis_is_definite: bool,
    /// The resolved minimum main size.
    pub resolved_minimum_main_size: f32,
    /// The hypothetical inner main size.
    pub hypothetical_inner_main: f32,
    /// The hypothetical outer main size.
    pub hypothetical_outer_main: f32,
}

thread_local! {
    /// Whether the current thread records containers passed to the stage.
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Containers recorded on the current thread while capture is active.
    static CAPTURED_CONTAINERS: RefCell<Vec<FlexBaseContainerInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording container inputs passed to `determine_flex_base_size` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().clear());
}

/// Stop recording and return the containers captured since [`start_capture`].
pub fn stop_capture() -> Vec<FlexBaseContainerInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().drain(..).collect())
}

fn container_input_from_sizing(container: &FlexBaseContainerSizing) -> FlexBaseContainerInput {
    FlexBaseContainerInput {
        dir: container.dir,
        available_space: container.available_space,
        cross_axis_parent_size: container.cross_axis_parent_size,
        has_definite_cross_size: container.has_definite_cross_size,
        is_wrap: container.is_wrap,
        line_count: container.line_count,
        gap_cross: container.gap_cross,
        items: Vec::new(),
    }
}

/// Convert one internal prepared item into its public captured form.
pub(super) fn capture_item_input(
    item: &FlexBaseItemSizing,
    measured_max: Option<f32>,
    measured_min: Option<f32>,
) -> FlexBaseItemInput {
    FlexBaseItemInput {
        size: item.size,
        min_size: item.min_size,
        max_size: item.max_size,
        aspect_ratio: item.aspect_ratio,
        align_self: item.align_self,
        overflow: item.overflow,
        margin: item.margin,
        margin_is_auto: item.margin_is_auto,
        padding: item.padding,
        border: item.border,
        flex_basis: match item.flex_basis {
            FlexBasisPrepared::Definite(value) => FlexBasisInput::Definite(value),
            FlexBasisPrepared::Measure(available) => FlexBasisInput::Measure(available),
        },
        measured_max_content_main: measured_max.unwrap_or(0.0),
        measured_min_content_main: measured_min.unwrap_or(0.0),
    }
}

/// Record one container input if capture is active on this thread.
pub(super) fn capture_container(container: &FlexBaseContainerSizing, items: Vec<FlexBaseItemInput>) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    let mut input = container_input_from_sizing(container);
    input.items = items;
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().push(input));
}

fn container_from_input(input: &FlexBaseContainerInput) -> FlexBaseContainerSizing {
    FlexBaseContainerSizing {
        dir: input.dir,
        available_space: input.available_space,
        cross_axis_parent_size: input.cross_axis_parent_size,
        has_definite_cross_size: input.has_definite_cross_size,
        is_wrap: input.is_wrap,
        line_count: input.line_count,
        gap_cross: input.gap_cross,
    }
}

fn item_from_input(input: &FlexBaseItemInput) -> FlexBaseItemSizing {
    FlexBaseItemSizing {
        size: input.size,
        min_size: input.min_size,
        max_size: input.max_size,
        aspect_ratio: input.aspect_ratio,
        align_self: input.align_self,
        overflow: input.overflow,
        margin: input.margin,
        margin_is_auto: input.margin_is_auto,
        padding: input.padding,
        border: input.border,
        flex_basis: match input.flex_basis {
            FlexBasisInput::Definite(value) => FlexBasisPrepared::Definite(value),
            FlexBasisInput::Measure(available) => FlexBasisPrepared::Measure(available),
        },
    }
}

fn output_from_internal(output: FlexBaseInternalOutput) -> FlexBaseItemOutput {
    FlexBaseItemOutput {
        flex_basis: output.flex_basis,
        inner_flex_basis: output.inner_flex_basis,
        flex_basis_is_definite: output.flex_basis_is_definite,
        resolved_minimum_main_size: output.resolved_minimum_main_size,
        hypothetical_inner_main: output.hypothetical_inner_main,
        hypothetical_outer_main: output.hypothetical_outer_main,
    }
}

fn available_space_supported(space: AvailableSpace) -> bool {
    match space {
        AvailableSpace::Definite(value) => value.is_finite(),
        AvailableSpace::MinContent | AvailableSpace::MaxContent => true,
    }
}

fn container_fields_supported(container: &FlexBaseContainerSizing, available_space: Size<AvailableSpace>) -> bool {
    available_space_supported(available_space.width)
        && available_space_supported(available_space.height)
        && container.cross_axis_parent_size.is_none_or(|value| value.is_finite())
        && container.gap_cross.is_finite()
}

fn rect_supported(rect: Rect<f32>) -> bool {
    rect.left.is_finite() && rect.right.is_finite() && rect.top.is_finite() && rect.bottom.is_finite()
}

fn option_size_supported(size: Size<Option<f32>>) -> bool {
    size.width.is_none_or(|value| value.is_finite()) && size.height.is_none_or(|value| value.is_finite())
}

fn item_fast_path_supported(item: &FlexBaseItemSizing) -> bool {
    let FlexBasisPrepared::Definite(basis) = item.flex_basis else {
        return false;
    };
    if !basis.is_finite() {
        return false;
    }
    option_size_supported(item.size)
        && option_size_supported(item.min_size)
        && option_size_supported(item.max_size)
        && rect_supported(item.margin)
        && rect_supported(item.padding)
        && rect_supported(item.border)
        && item.aspect_ratio.is_none_or(|ratio| ratio.is_finite() && ratio > 0.0)
}

fn style_min_main_supported(item: &FlexBaseItemSizing, dir: FlexDirection) -> bool {
    let style_min = item.min_size.or(item.overflow.map(Overflow::maybe_into_automatic_min_size).into()).main(dir);
    style_min.is_some_and(|value| value.is_finite())
}

fn item_supported(container: &FlexBaseContainerSizing, item: &FlexBaseItemSizing) -> bool {
    item_fast_path_supported(item) && style_min_main_supported(item, container.dir)
}

/// Whether an internal item is in the candidate's definite fast-path domain.
pub(super) fn internal_supported(container: &FlexBaseContainerSizing, item: &FlexBaseItemSizing) -> bool {
    container_fields_supported(container, container.available_space) && item_supported(container, item)
}

/// Whether a public container input is in the candidate's supported domain.
pub fn research_supported(input: &FlexBaseContainerInput) -> bool {
    if input.items.is_empty() {
        return false;
    }
    let container = container_from_input(input);
    container_fields_supported(&container, input.available_space)
        && input.items.iter().all(|item| item_supported(&container, &item_from_input(item)))
}

/// Precomputed scalar fields needed by GPU fast-path kernels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastPathFields {
    pub(crate) basis: f32,
    pub(crate) style_min_main: f32,
    pub(crate) transferred_min_main: Option<f32>,
    pub(crate) transferred_max_main: Option<f32>,
    pub(crate) padding_border_sum: f32,
    pub(crate) margin_main: f32,
}

/// Extract the fast-path scalar fields for one public item, or `None` if the
/// item is outside the fully-definite supported domain.
#[allow(dead_code)]
pub(crate) fn fast_path_fields(container: &FlexBaseContainerInput, item: &FlexBaseItemInput) -> Option<FastPathFields> {
    let container_sizing = container_from_input(container);
    let item_sizing = item_from_input(item);
    if !container_fields_supported(&container_sizing, container.available_space)
        || !item_supported(&container_sizing, &item_sizing)
    {
        return None;
    }
    let dir = container_sizing.dir;
    let FlexBasisPrepared::Definite(basis) = item_sizing.flex_basis else {
        return None;
    };
    let style_min_main = style_min_main(&item_sizing, dir)?;
    let transferred_min_size = item_sizing.min_size.maybe_apply_aspect_ratio(item_sizing.aspect_ratio);
    let transferred_max_size = item_sizing.max_size.maybe_apply_aspect_ratio(item_sizing.aspect_ratio);
    Some(FastPathFields {
        basis,
        style_min_main,
        transferred_min_main: transferred_min_size.main(dir),
        transferred_max_main: transferred_max_size.main(dir),
        padding_border_sum: item_sizing.padding.main_axis_sum(dir) + item_sizing.border.main_axis_sum(dir),
        margin_main: item_sizing.margin.main_axis_sum(dir),
    })
}

fn style_min_main(item: &FlexBaseItemSizing, dir: FlexDirection) -> Option<f32> {
    item.min_size.or(item.overflow.map(Overflow::maybe_into_automatic_min_size).into()).main(dir)
}

/// The candidate fast path: fully-definite flex basis and style minimum main
/// size, so no child measurement or cross-axis availability computation is
/// needed.
fn solve_item_fast(container: &FlexBaseContainerSizing, item: &FlexBaseItemSizing) -> Option<FlexBaseInternalOutput> {
    let dir = container.dir;
    let FlexBasisPrepared::Definite(basis) = item.flex_basis else {
        return None;
    };
    let style_min = style_min_main(item, dir)?;
    let transferred_min_size = item.min_size.maybe_apply_aspect_ratio(item.aspect_ratio);
    let transferred_max_size = item.max_size.maybe_apply_aspect_ratio(item.aspect_ratio);
    let padding_border_sum = item.padding.main_axis_sum(dir) + item.border.main_axis_sum(dir);
    let flex_basis = basis.max(padding_border_sum);
    let inner_flex_basis = flex_basis - padding_border_sum;
    let hypothetical_inner_min_main =
        style_min.maybe_max(transferred_min_size.main(dir)).maybe_max(Some(padding_border_sum));
    let hypothetical_inner_main =
        flex_basis.maybe_clamp(Some(hypothetical_inner_min_main), transferred_max_size.main(dir));
    let hypothetical_outer_main = hypothetical_inner_main + item.margin.main_axis_sum(dir);
    Some(FlexBaseInternalOutput {
        flex_basis,
        inner_flex_basis,
        flex_basis_is_definite: true,
        resolved_minimum_main_size: style_min,
        hypothetical_inner_main,
        hypothetical_outer_main,
    })
}

/// Try the candidate at the Taffy base-size seam. Returns `true` when every
/// item in the container is in the supported domain and the candidate solved
/// the whole container; otherwise captures the container and lets stock handle
/// it.
pub(super) fn try_determine_flex_base_size(
    tree: &mut impl LayoutFlexboxContainer,
    constants: &AlgoConstants,
    available_space: Size<AvailableSpace>,
    flex_items: &mut [FlexItem],
) -> bool {
    let dir = constants.dir;
    let container = FlexBaseContainerSizing {
        dir,
        available_space,
        cross_axis_parent_size: constants.node_inner_size.cross(dir),
        has_definite_cross_size: constants.has_definite_cross_size,
        is_wrap: constants.is_wrap,
        #[cfg(feature = "flexbox_balance")]
        line_count: constants.line_count,
        #[cfg(not(feature = "flexbox_balance"))]
        line_count: None,
        gap_cross: constants.gap.cross(dir),
    };

    let mut prepared = Vec::with_capacity(flex_items.len());
    for child in flex_items.iter() {
        let child_style = tree.get_flexbox_child_style(child.node);
        let box_sizing_adjustment = child.box_sizing_adjustment(&child_style).main(dir);
        let percent_resolution_main_size =
            if constants.known_main_size_is_definite { constants.node_inner_size.main(dir) } else { None };
        let flex_basis_style = child_style.flex_basis();
        let flex_basis = flex_basis_style
            .maybe_resolve(percent_resolution_main_size, |val, basis| tree.calc(val, basis))
            .maybe_add(box_sizing_adjustment);
        let main_size = child.size.main(dir);
        let main_stretch_size = percent_resolution_main_size.maybe_sub(child.margin.main_axis_sum(dir)).maybe_max(0.0);

        let flex_basis = if flex_basis_style.is_content() {
            FlexBasisPrepared::Measure(None)
        } else if flex_basis_style.is_sizing_keyword() {
            match resolve_sizing_keyword(
                flex_basis_style,
                main_stretch_size,
                percent_resolution_main_size,
                |val, basis| tree.calc(val, basis),
            ) {
                Some(SizingKeywordResolution::Exact(size)) => FlexBasisPrepared::Definite(size),
                Some(SizingKeywordResolution::Measure(available)) => FlexBasisPrepared::Measure(Some(available)),
                None => FlexBasisPrepared::Measure(None),
            }
        } else if let Some(value) = flex_basis.or(main_size.filter(|_| flex_basis_style.is_auto())) {
            FlexBasisPrepared::Definite(value)
        } else if flex_basis_style.is_auto() {
            match resolve_sizing_keyword(
                child.size_style.main(dir),
                main_stretch_size,
                percent_resolution_main_size,
                |val, basis| tree.calc(val, basis),
            ) {
                Some(SizingKeywordResolution::Exact(size)) => FlexBasisPrepared::Definite(size),
                Some(SizingKeywordResolution::Measure(available)) => FlexBasisPrepared::Measure(Some(available)),
                None => FlexBasisPrepared::Measure(None),
            }
        } else {
            FlexBasisPrepared::Measure(None)
        };
        drop(child_style);
        prepared.push(FlexBaseItemSizing {
            size: child.size,
            min_size: child.min_size,
            max_size: child.max_size,
            aspect_ratio: child.aspect_ratio,
            align_self: child.align_self,
            overflow: child.overflow,
            margin: child.margin,
            margin_is_auto: child.margin_is_auto,
            padding: child.padding,
            border: child.border,
            flex_basis,
        });
    }

    let all_supported = prepared.iter().all(|item| internal_supported(&container, item));
    if CAPTURE_ACTIVE.with(|active| active.get()) {
        let captured_items = prepared.iter().map(|item| capture_item_input(item, None, None)).collect();
        capture_container(&container, captured_items);
    }
    if !all_supported {
        return false;
    }

    for (child, item) in flex_items.iter_mut().zip(prepared.iter()) {
        if let Some(output) = solve_item_fast(&container, item) {
            child.flex_basis = output.flex_basis;
            child.inner_flex_basis = output.inner_flex_basis;
            child.flex_basis_is_definite = output.flex_basis_is_definite;
            child.resolved_minimum_main_size = output.resolved_minimum_main_size;
            child.hypothetical_inner_size.set_main(dir, output.hypothetical_inner_main);
            child.hypothetical_outer_size.set_main(dir, output.hypothetical_outer_main);
        }
    }
    true
}

/// Run the stock base-size stage on one public container input.
pub fn solve_container_stock(input: &FlexBaseContainerInput) -> Vec<FlexBaseItemOutput> {
    let container = container_from_input(input);
    input
        .items
        .iter()
        .map(|item_input| {
            let item = item_from_input(item_input);
            let mut measure =
                |kind: FlexMeasureKind, _: Size<Option<f32>>, _: Size<Option<f32>>, _: Size<AvailableSpace>| match kind
                {
                    FlexMeasureKind::MaxContentMain => item_input.measured_max_content_main,
                    FlexMeasureKind::MinContentMain => item_input.measured_min_content_main,
                };
            output_from_internal(resolve_flex_base_item(&container, &item, &mut measure))
        })
        .collect()
}

/// Run the candidate solver on one public container input, returning `None`
/// when any item is outside the supported domain.
pub fn solve_container_research(input: &FlexBaseContainerInput) -> Option<Vec<FlexBaseItemOutput>> {
    if !research_supported(input) {
        return None;
    }
    let container = container_from_input(input);
    input
        .items
        .iter()
        .map(|item_input| {
            let item = item_from_input(item_input);
            solve_item_fast(&container, &item).map(output_from_internal)
        })
        .collect()
}

/// Run the candidate with CPU parallelism inside one container: items are
/// chunked across threads because each item is independent.
pub fn solve_container_research_items_parallel(
    input: &FlexBaseContainerInput,
    threads: usize,
) -> Option<Vec<FlexBaseItemOutput>> {
    if !research_supported(input) {
        return None;
    }
    let container = container_from_input(input);
    let threads = threads.max(1).min(input.items.len());
    let chunk_size = input.items.len().div_ceil(threads);
    let chunk_outputs: Vec<Vec<Option<FlexBaseItemOutput>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .items
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|item_input| {
                            let item = item_from_input(item_input);
                            solve_item_fast(&container, &item).map(output_from_internal)
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("item worker panicked")).collect()
    });
    chunk_outputs.into_iter().flatten().collect()
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_container_dispatch(input: &FlexBaseContainerInput) -> Vec<FlexBaseItemOutput> {
    solve_container_research(input).unwrap_or_else(|| solve_container_stock(input))
}

/// Run the stock stage over a batch of containers.
pub fn solve_batch_stock(inputs: &[FlexBaseContainerInput]) -> Vec<Vec<FlexBaseItemOutput>> {
    inputs.iter().map(solve_container_stock).collect()
}

/// Run the candidate solver over a batch of containers.
pub fn solve_batch_research(inputs: &[FlexBaseContainerInput]) -> Vec<Option<Vec<FlexBaseItemOutput>>> {
    inputs.iter().map(solve_container_research).collect()
}

/// Run the research dispatch path over a batch sequentially.
pub fn solve_batch_dispatch(inputs: &[FlexBaseContainerInput]) -> Vec<Vec<FlexBaseItemOutput>> {
    inputs.iter().map(solve_container_dispatch).collect()
}

/// Run the research dispatch path over a batch using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(
    inputs: &[FlexBaseContainerInput],
    threads: usize,
) -> Vec<Vec<FlexBaseItemOutput>> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1);
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<Vec<FlexBaseItemOutput>>> = vec![None; inputs.len()];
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

struct PreparedContainer {
    container: FlexBaseContainerSizing,
    items: Vec<PreparedItem>,
}

struct PreparedItem {
    item: FlexBaseItemSizing,
    measured_max: f32,
    measured_min: f32,
    supported: bool,
    output: FlexBaseInternalOutput,
}

/// Prebuilt batch of flex containers for measuring solver cores without input
/// conversion or per-call allocations.
pub struct PreparedFlexBaseBatch {
    containers: Vec<PreparedContainer>,
    supported_items: usize,
    total_items: usize,
}

impl PreparedFlexBaseBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[FlexBaseContainerInput]) -> Self {
        let mut supported_items = 0usize;
        let mut total_items = 0usize;
        let containers = inputs
            .iter()
            .map(|input| {
                let container = container_from_input(input);
                let container_supported = container_fields_supported(&container, input.available_space);
                let items = input
                    .items
                    .iter()
                    .map(|item_input| {
                        let item = item_from_input(item_input);
                        let supported = container_supported && item_supported(&container, &item);
                        total_items += 1;
                        if supported {
                            supported_items += 1;
                        }
                        PreparedItem {
                            item,
                            measured_max: item_input.measured_max_content_main,
                            measured_min: item_input.measured_min_content_main,
                            supported,
                            output: FlexBaseInternalOutput {
                                flex_basis: 0.0,
                                inner_flex_basis: 0.0,
                                flex_basis_is_definite: false,
                                resolved_minimum_main_size: 0.0,
                                hypothetical_inner_main: 0.0,
                                hypothetical_outer_main: 0.0,
                            },
                        }
                    })
                    .collect();
                let _ = container_supported;
                PreparedContainer { container, items }
            })
            .collect();
        Self { containers, supported_items, total_items }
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

    /// Number of items supported by the candidate.
    pub fn supported_count(&self) -> usize {
        self.supported_items
    }

    /// Reset outputs to zero.
    pub fn reset(&mut self) {
        for container in self.containers.iter_mut() {
            for item in container.items.iter_mut() {
                item.output = FlexBaseInternalOutput {
                    flex_basis: 0.0,
                    inner_flex_basis: 0.0,
                    flex_basis_is_definite: false,
                    resolved_minimum_main_size: 0.0,
                    hypothetical_inner_main: 0.0,
                    hypothetical_outer_main: 0.0,
                };
            }
        }
    }

    /// Solve every item with the stock implementation.
    pub fn solve_stock(&mut self) {
        for container in self.containers.iter_mut() {
            for prepared in container.items.iter_mut() {
                let item = prepared.item;
                let measured_max = prepared.measured_max;
                let measured_min = prepared.measured_min;
                let mut measure =
                    |kind: FlexMeasureKind, _: Size<Option<f32>>, _: Size<Option<f32>>, _: Size<AvailableSpace>| {
                        match kind {
                            FlexMeasureKind::MaxContentMain => measured_max,
                            FlexMeasureKind::MinContentMain => measured_min,
                        }
                    };
                prepared.output = resolve_flex_base_item(&container.container, &item, &mut measure);
            }
        }
    }

    /// Solve every item with the research dispatch path.
    pub fn solve_research(&mut self) {
        for container in self.containers.iter_mut() {
            for prepared in container.items.iter_mut() {
                if prepared.supported {
                    if let Some(output) = solve_item_fast(&container.container, &prepared.item) {
                        prepared.output = output;
                        continue;
                    }
                }
                let item = prepared.item;
                let measured_max = prepared.measured_max;
                let measured_min = prepared.measured_min;
                let mut measure =
                    |kind: FlexMeasureKind, _: Size<Option<f32>>, _: Size<Option<f32>>, _: Size<AvailableSpace>| {
                        match kind {
                            FlexMeasureKind::MaxContentMain => measured_max,
                            FlexMeasureKind::MinContentMain => measured_min,
                        }
                    };
                prepared.output = resolve_flex_base_item(&container.container, &item, &mut measure);
            }
        }
    }

    /// Collect the observable outputs of every container.
    pub fn outputs(&self) -> Vec<Vec<FlexBaseItemOutput>> {
        self.containers
            .iter()
            .map(|container| container.items.iter().map(|item| output_from_internal(item.output)).collect())
            .collect()
    }
}
