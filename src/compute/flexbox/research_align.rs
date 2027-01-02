//! Research harness for CSS Flexbox §9.5/§9.6 main-axis free-space
//! distribution and cross-axis alignment:
//! - `distribute_remaining_free_space`,
//! - `resolve_cross_axis_auto_margins` and `align_flex_items_along_cross_axis`,
//! - `align_flex_lines_per_align_content`.
//!
//! The prepared input carries the container alignment scalars and per-line item
//! state after used sizes. Inputs outside the prepared domain fall back to the
//! stock stages.
#![allow(clippy::missing_docs_in_private_items)]

use super::{AlgoConstants, FlexItem, FlexLine};
use crate::compute::common::alignment::{apply_alignment_fallback, compute_alignment_offset};
use crate::geometry::{Point, Rect, Size};
use crate::style::{
    AlignContent, AlignContentKeyword, AlignItems, AlignItemsKeyword, AlignSelf, Contain, Direction, FlexDirection,
    JustifyContent, Overflow,
};
use crate::tree::{NodeId, OofCandidates};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// Prepared inputs for one container's main-axis distribution and cross-axis
/// auto-margin/alignment stages.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexAlignContainerInput {
    /// The container's flex direction.
    pub dir: FlexDirection,
    /// The container's layout direction (used for RTL column cross reversal).
    pub layout_direction: Direction,
    /// Whether lines are stacked in reverse cross order (`wrap-reverse`).
    pub is_wrap_reverse: bool,
    /// Whether wrapping is enabled (used by column baseline alignment).
    pub is_wrap: bool,
    /// The main-axis gap between items.
    pub gap_main: f32,
    /// The cross-axis gap between lines.
    pub gap_cross: f32,
    /// The container's inner size after main/cross size determination.
    pub inner_container_size: Size<f32>,
    /// The resolved `justify-content` alignment.
    pub justify_content: JustifyContent,
    /// The resolved `align-content` alignment.
    pub align_content: AlignContent,
    /// The sum of all flex line cross sizes (the pre-gap total).
    pub total_line_cross_size: f32,
    /// Collected flex lines with item outer sizes and initial margins/offsets.
    pub lines: Vec<FlexAlignLineInput>,
}

/// Prepared inputs for one flex line.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexAlignLineInput {
    /// The used cross size of the line.
    pub cross_size: f32,
    /// Items on the line, in flex order.
    pub items: Vec<FlexAlignItemInput>,
}

/// Prepared inputs for one flex item at the alignment stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexAlignItemInput {
    /// The item's outer target size (used main/cross space).
    pub outer_target_size: Size<f32>,
    /// The item's margins before auto-margin resolution.
    pub margin: Rect<f32>,
    /// Which margins are auto.
    pub margin_is_auto: Rect<bool>,
    /// The item's initial main offset (overwritten by main alignment).
    pub offset_main: f32,
    /// The item's initial cross offset (kept when cross auto margins apply).
    pub offset_cross: f32,
    /// The item's baseline in container cross coordinates.
    pub baseline: f32,
    /// The item's resolved self-alignment.
    pub align_self: AlignSelf,
}

/// Observable outputs for one flex item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexAlignItemOutput {
    /// Margins after main and cross auto-margin resolution.
    pub margin: Rect<f32>,
    /// Main-axis alignment offset.
    pub offset_main: f32,
    /// Cross-axis alignment offset.
    pub offset_cross: f32,
}

/// Observable outputs for one flex line.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexAlignLineOutput {
    /// Cross-axis offset assigned by `align-content`.
    pub offset_cross: f32,
    /// Per-item outputs in flex order.
    pub items: Vec<FlexAlignItemOutput>,
}

/// Observable outputs for one container.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexAlignOutput {
    /// Per-line outputs in line order.
    pub lines: Vec<FlexAlignLineOutput>,
}

/// Scalar line fields packed for the GPU alignment kernels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuFlexAlignLineFields {
    pub item_start: f32,
    pub item_count: f32,
    pub cross_size: f32,
    pub total_line_cross_size: f32,
    pub inner_main: f32,
    pub inner_cross: f32,
    pub gap_main: f32,
    pub gap_cross: f32,
    pub is_row: f32,
    pub dir_reverse: f32,
    pub is_column: f32,
    pub is_wrap_reverse: f32,
    pub is_wrap: f32,
    pub layout_rtl: f32,
    pub justify_keyword: f32,
    pub justify_safe: f32,
    pub align_content_keyword: f32,
    pub align_content_safe: f32,
    pub line_index: f32,
    pub num_lines: f32,
}

/// Scalar item fields packed for the GPU alignment kernels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuFlexAlignItemFields {
    pub outer_main: f32,
    pub outer_cross: f32,
    pub margin_left: f32,
    pub margin_right: f32,
    pub margin_top: f32,
    pub margin_bottom: f32,
    pub auto_left: f32,
    pub auto_right: f32,
    pub auto_top: f32,
    pub auto_bottom: f32,
    pub offset_cross_initial: f32,
    pub baseline: f32,
    pub align_keyword: f32,
    pub align_safe: f32,
    pub baseline_default: f32,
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
    static CAPTURED_CONTAINERS: RefCell<Vec<FlexAlignContainerInput>> = const { RefCell::new(Vec::new()) };
    static PENDING_CONTAINER: RefCell<Option<FlexAlignContainerInput>> = const { RefCell::new(None) };
}

/// Start recording alignment-stage inputs on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().clear());
    PENDING_CONTAINER.with(|pending| pending.borrow_mut().take());
}

/// Stop recording and return the containers captured since [`start_capture`].
pub fn stop_capture() -> Vec<FlexAlignContainerInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    PENDING_CONTAINER.with(|pending| pending.borrow_mut().take());
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().drain(..).collect())
}

fn prepared_item_from_flex_item(item: &FlexItem) -> FlexAlignItemInput {
    FlexAlignItemInput {
        outer_target_size: item.outer_target_size,
        margin: item.margin,
        margin_is_auto: item.margin_is_auto,
        offset_main: item.offset_main,
        offset_cross: item.offset_cross,
        baseline: item.baseline,
        align_self: item.align_self,
    }
}

fn container_input_from_internal(constants: &AlgoConstants, flex_lines: &[FlexLine<'_>]) -> FlexAlignContainerInput {
    FlexAlignContainerInput {
        dir: constants.dir,
        layout_direction: constants.layout_direction,
        is_wrap_reverse: constants.is_wrap_reverse,
        is_wrap: constants.is_wrap,
        gap_main: constants.gap.main(constants.dir),
        gap_cross: constants.gap.cross(constants.dir),
        inner_container_size: constants.inner_container_size,
        justify_content: constants.justify_content,
        align_content: constants.align_content,
        total_line_cross_size: 0.0,
        lines: flex_lines
            .iter()
            .map(|line| FlexAlignLineInput {
                cross_size: line.cross_size,
                items: line.items.iter().map(prepared_item_from_flex_item).collect(),
            })
            .collect(),
    }
}

/// Capture the state entering main/cross alignment.
pub(super) fn capture_before_alignment(constants: &AlgoConstants, flex_lines: &[FlexLine<'_>]) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    let input = container_input_from_internal(constants, flex_lines);
    PENDING_CONTAINER.with(|pending| *pending.borrow_mut() = Some(input));
}

/// Complete a pending capture once the used container cross size is known.
pub(super) fn finish_capture_before_align_content(constants: &AlgoConstants, total_line_cross_size: f32) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    PENDING_CONTAINER.with(|pending| {
        if let Some(mut input) = pending.borrow_mut().take() {
            input.inner_container_size = constants.inner_container_size;
            input.total_line_cross_size = total_line_cross_size;
            CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().push(input));
        }
    });
}

/// The container alignment scalars shared by all stages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AlignContext {
    pub dir: FlexDirection,
    pub layout_direction: Direction,
    pub is_wrap_reverse: bool,
    pub is_wrap: bool,
    pub gap_main: f32,
    pub gap_cross: f32,
    pub inner_container_size: Size<f32>,
    pub justify_content: JustifyContent,
    pub align_content: AlignContent,
    pub total_line_cross_size: f32,
}

fn context_from_input(input: &FlexAlignContainerInput) -> AlignContext {
    AlignContext {
        dir: input.dir,
        layout_direction: input.layout_direction,
        is_wrap_reverse: input.is_wrap_reverse,
        is_wrap: input.is_wrap,
        gap_main: input.gap_main,
        gap_cross: input.gap_cross,
        inner_container_size: input.inner_container_size,
        justify_content: input.justify_content,
        align_content: input.align_content,
        total_line_cross_size: input.total_line_cross_size,
    }
}

fn participates_in_baseline(ctx: &AlignContext, item: &FlexAlignItemInput) -> bool {
    let dir = ctx.dir;
    item.align_self == AlignSelf::BASELINE
        && !item.margin_is_auto.cross_start(dir)
        && !item.margin_is_auto.cross_end(dir)
}

fn align_item_cross(
    ctx: &AlignContext,
    item: &FlexAlignItemInput,
    free_space: f32,
    max_baseline: f32,
    max_baseline_to_bottom_distance: f32,
) -> f32 {
    let dir = ctx.dir;
    let cross_axis_should_reverse = dir.is_column() && matches!(ctx.layout_direction, Direction::Rtl);
    let align_keyword =
        if item.align_self.is_safe() && free_space < 0.0 { AlignItemsKeyword::Start } else { item.align_self.keyword };
    match align_keyword {
        AlignItemsKeyword::Start => {
            if cross_axis_should_reverse {
                free_space
            } else {
                0.0
            }
        }
        AlignItemsKeyword::FlexStart => {
            if ctx.is_wrap_reverse ^ cross_axis_should_reverse {
                free_space
            } else {
                0.0
            }
        }
        AlignItemsKeyword::End => {
            if cross_axis_should_reverse {
                0.0
            } else {
                free_space
            }
        }
        AlignItemsKeyword::FlexEnd => {
            if ctx.is_wrap_reverse ^ cross_axis_should_reverse {
                0.0
            } else {
                free_space
            }
        }
        AlignItemsKeyword::Center => free_space / 2.0,
        AlignItemsKeyword::Baseline => {
            if dir.is_row() {
                if ctx.is_wrap_reverse {
                    let line_cross_size = free_space + item.outer_target_size.cross(dir);
                    line_cross_size - max_baseline_to_bottom_distance - item.baseline
                } else {
                    max_baseline - item.baseline
                }
            } else {
                let baseline_column_should_reverse = cross_axis_should_reverse && !ctx.is_wrap;
                if ctx.is_wrap_reverse ^ baseline_column_should_reverse { free_space } else { 0.0 }
            }
        }
        AlignItemsKeyword::Stretch => {
            if ctx.is_wrap_reverse ^ cross_axis_should_reverse {
                free_space
            } else {
                0.0
            }
        }
        AlignItemsKeyword::Normal | AlignItemsKeyword::SelfStart | AlignItemsKeyword::SelfEnd => {
            // Excluded by the supported-domain check.
            0.0
        }
    }
}

fn sum_axis_gaps(gap: f32, num_items: usize) -> f32 {
    if num_items <= 1 { 0.0 } else { gap * (num_items - 1) as f32 }
}

fn align_content_mode_free_space(ctx: &AlignContext, num_lines: usize) -> (f32, AlignContentKeyword) {
    let total_cross_axis_gap = sum_axis_gaps(ctx.gap_cross, num_lines);
    let free_space = ctx.inner_container_size.cross(ctx.dir) - ctx.total_line_cross_size - total_cross_axis_gap;
    let mode = apply_alignment_fallback(free_space, num_lines, ctx.align_content);
    (free_space, mode)
}

fn line_offset_cross(ctx: &AlignContext, line_index: usize, num_lines: usize) -> f32 {
    let (free_space, mode) = align_content_mode_free_space(ctx, num_lines);
    let is_first = if ctx.is_wrap_reverse { line_index + 1 == num_lines } else { line_index == 0 };
    compute_alignment_offset(free_space, num_lines, ctx.gap_cross, mode, ctx.is_wrap_reverse, is_first)
}

/// Solve one line's main-axis distribution, cross auto margins and item cross
/// alignment into `line_output`.
pub(crate) fn solve_line_main_cross_into(
    ctx: &AlignContext,
    line: &mut FlexAlignLineInput,
    line_output: &mut FlexAlignLineOutput,
) {
    record_candidate_call();
    let dir = ctx.dir;
    let num_items = line.items.len();
    let total_main_axis_gap = sum_axis_gaps(ctx.gap_main, num_items);
    let used_space: f32 =
        total_main_axis_gap + line.items.iter().map(|item| item.outer_target_size.main(dir)).sum::<f32>();
    let mut free_space = ctx.inner_container_size.main(dir) - used_space;
    let mut num_auto_margins = 0usize;
    for item in &line.items {
        if item.margin_is_auto.main_start(dir) {
            num_auto_margins += 1;
        }
        if item.margin_is_auto.main_end(dir) {
            num_auto_margins += 1;
        }
    }
    let main_auto_active = free_space > 0.0 && num_auto_margins > 0;
    let main_margin = if main_auto_active {
        let margin = free_space / num_auto_margins as f32;
        free_space = 0.0;
        margin
    } else {
        0.0
    };
    let justify_content_mode = apply_alignment_fallback(free_space, num_items, ctx.justify_content);

    let max_baseline: f32 = line.items.iter().map(|item| item.baseline).fold(0.0, |acc, x| acc.max(x));
    let max_baseline_to_bottom_distance: f32 = line
        .items
        .iter()
        .filter(|item| participates_in_baseline(ctx, item))
        .map(|item| item.outer_target_size.cross(dir) - item.baseline)
        .fold(0.0, |acc, x| acc.max(x));

    for (index, item) in line.items.iter_mut().enumerate() {
        if main_auto_active {
            if item.margin_is_auto.main_start(dir) {
                if dir.is_row() {
                    item.margin.left = main_margin;
                } else {
                    item.margin.top = main_margin;
                }
            }
            if item.margin_is_auto.main_end(dir) {
                if dir.is_row() {
                    item.margin.right = main_margin;
                } else {
                    item.margin.bottom = main_margin;
                }
            }
        }
        let is_first = if dir.is_reverse() { index + 1 == num_items } else { index == 0 };
        item.offset_main = compute_alignment_offset(
            free_space,
            num_items,
            ctx.gap_main,
            justify_content_mode,
            dir.is_reverse(),
            is_first,
        );

        let free_cross = line.cross_size - item.outer_target_size.cross(dir);
        if item.margin_is_auto.cross_start(dir) && item.margin_is_auto.cross_end(dir) {
            let half = free_cross / 2.0;
            if dir.is_row() {
                item.margin.top = half;
                item.margin.bottom = half;
            } else {
                item.margin.left = half;
                item.margin.right = half;
            }
        } else if item.margin_is_auto.cross_start(dir) {
            if dir.is_row() {
                item.margin.top = free_cross;
            } else {
                item.margin.left = free_cross;
            }
        } else if item.margin_is_auto.cross_end(dir) {
            if dir.is_row() {
                item.margin.bottom = free_cross;
            } else {
                item.margin.right = free_cross;
            }
        } else {
            item.offset_cross = align_item_cross(ctx, item, free_cross, max_baseline, max_baseline_to_bottom_distance);
        }
        line_output.items[index] =
            FlexAlignItemOutput { margin: item.margin, offset_main: item.offset_main, offset_cross: item.offset_cross };
    }
}

/// Solve one line's align-content offset into `line_output`.
pub(crate) fn solve_line_align_content_into(
    ctx: &AlignContext,
    line_index: usize,
    num_lines: usize,
    line_output: &mut FlexAlignLineOutput,
) {
    record_candidate_call();
    line_output.offset_cross = line_offset_cross(ctx, line_index, num_lines);
}

fn solve_line_candidate(
    ctx: &AlignContext,
    line: &FlexAlignLineInput,
    line_index: usize,
    num_lines: usize,
) -> FlexAlignLineOutput {
    let mut work = line.clone();
    let mut output = FlexAlignLineOutput {
        offset_cross: 0.0,
        items: vec![FlexAlignItemOutput { margin: Rect::ZERO, offset_main: 0.0, offset_cross: 0.0 }; work.items.len()],
    };
    solve_line_main_cross_into(ctx, &mut work, &mut output);
    solve_line_align_content_into(ctx, line_index, num_lines, &mut output);
    output
}

fn solve_container_candidate_in_place(
    ctx: &AlignContext,
    lines: &mut [FlexAlignLineInput],
    output: &mut FlexAlignOutput,
) {
    let num_lines = lines.len();
    for (line_index, (line, line_output)) in lines.iter_mut().zip(output.lines.iter_mut()).enumerate() {
        if !line.items.is_empty() {
            solve_line_main_cross_into(ctx, line, line_output);
        }
        solve_line_align_content_into(ctx, line_index, num_lines, line_output);
    }
}

fn available_alignment_supported(align: AlignContent) -> bool {
    !matches!(align.keyword, AlignContentKeyword::Normal)
}

fn align_self_supported(align: AlignSelf) -> bool {
    !matches!(align.keyword, AlignItemsKeyword::Normal | AlignItemsKeyword::SelfStart | AlignItemsKeyword::SelfEnd)
}

fn rect_finite(rect: Rect<f32>) -> bool {
    rect.left.is_finite() && rect.right.is_finite() && rect.top.is_finite() && rect.bottom.is_finite()
}

fn item_supported(item: &FlexAlignItemInput) -> bool {
    item.outer_target_size.width.is_finite()
        && item.outer_target_size.height.is_finite()
        && rect_finite(item.margin)
        && item.offset_main.is_finite()
        && item.offset_cross.is_finite()
        && item.baseline.is_finite()
        && align_self_supported(item.align_self)
}

fn input_supported(input: &FlexAlignContainerInput) -> bool {
    !input.lines.is_empty()
        && input.lines.iter().all(|line| line.items.iter().all(item_supported))
        && input.inner_container_size.width.is_finite()
        && input.inner_container_size.height.is_finite()
        && input.gap_main.is_finite()
        && input.gap_cross.is_finite()
        && input.total_line_cross_size.is_finite()
        && input.lines.iter().all(|line| line.cross_size.is_finite())
        && available_alignment_supported(input.justify_content)
        && available_alignment_supported(input.align_content)
}

/// Whether a public container input is in the candidate's prepared domain.
pub fn research_supported(input: &FlexAlignContainerInput) -> bool {
    input_supported(input)
}

fn align_content_keyword_code(keyword: AlignContentKeyword) -> Option<f32> {
    Some(match keyword {
        AlignContentKeyword::Start => 0.0,
        AlignContentKeyword::FlexStart => 1.0,
        AlignContentKeyword::End => 2.0,
        AlignContentKeyword::FlexEnd => 3.0,
        AlignContentKeyword::Center => 4.0,
        AlignContentKeyword::Stretch => 5.0,
        AlignContentKeyword::SpaceBetween => 6.0,
        AlignContentKeyword::SpaceAround => 7.0,
        AlignContentKeyword::SpaceEvenly => 8.0,
        AlignContentKeyword::Normal => return None,
    })
}

fn align_self_keyword_code(keyword: AlignItemsKeyword) -> Option<f32> {
    Some(match keyword {
        AlignItemsKeyword::Start => 0.0,
        AlignItemsKeyword::FlexStart => 1.0,
        AlignItemsKeyword::End => 2.0,
        AlignItemsKeyword::FlexEnd => 3.0,
        AlignItemsKeyword::Center => 4.0,
        AlignItemsKeyword::Baseline => 5.0,
        AlignItemsKeyword::Stretch => 6.0,
        AlignItemsKeyword::Normal | AlignItemsKeyword::SelfStart | AlignItemsKeyword::SelfEnd => return None,
    })
}

/// Extract scalar fields for the GPU kernels, or `None` outside the prepared domain.
#[allow(dead_code)]
pub(crate) fn gpu_fields(
    input: &FlexAlignContainerInput,
) -> Option<(Vec<GpuFlexAlignLineFields>, Vec<GpuFlexAlignItemFields>)> {
    if !input_supported(input) {
        return None;
    }
    let dir = input.dir;
    let justify_keyword = align_content_keyword_code(input.justify_content.keyword)?;
    let align_content_keyword = align_content_keyword_code(input.align_content.keyword)?;
    let justify_safe = if input.justify_content.is_safe() { 1.0 } else { 0.0 };
    let align_content_safe = if input.align_content.is_safe() { 1.0 } else { 0.0 };
    let mut line_fields = Vec::with_capacity(input.lines.len());
    let mut item_fields = Vec::new();
    let mut item_start = 0usize;
    for (line_index, line) in input.lines.iter().enumerate() {
        line_fields.push(GpuFlexAlignLineFields {
            item_start: item_start as f32,
            item_count: line.items.len() as f32,
            cross_size: line.cross_size,
            total_line_cross_size: input.total_line_cross_size,
            inner_main: input.inner_container_size.main(dir),
            inner_cross: input.inner_container_size.cross(dir),
            gap_main: input.gap_main,
            gap_cross: input.gap_cross,
            is_row: if dir.is_row() { 1.0 } else { 0.0 },
            dir_reverse: if dir.is_reverse() { 1.0 } else { 0.0 },
            is_column: if dir.is_column() { 1.0 } else { 0.0 },
            is_wrap_reverse: if input.is_wrap_reverse { 1.0 } else { 0.0 },
            is_wrap: if input.is_wrap { 1.0 } else { 0.0 },
            layout_rtl: if matches!(input.layout_direction, Direction::Rtl) { 1.0 } else { 0.0 },
            justify_keyword,
            justify_safe,
            align_content_keyword,
            align_content_safe,
            line_index: line_index as f32,
            num_lines: input.lines.len() as f32,
        });
        for item in &line.items {
            item_fields.push(GpuFlexAlignItemFields {
                outer_main: item.outer_target_size.main(dir),
                outer_cross: item.outer_target_size.cross(dir),
                margin_left: item.margin.left,
                margin_right: item.margin.right,
                margin_top: item.margin.top,
                margin_bottom: item.margin.bottom,
                auto_left: if item.margin_is_auto.left { 1.0 } else { 0.0 },
                auto_right: if item.margin_is_auto.right { 1.0 } else { 0.0 },
                auto_top: if item.margin_is_auto.top { 1.0 } else { 0.0 },
                auto_bottom: if item.margin_is_auto.bottom { 1.0 } else { 0.0 },
                offset_cross_initial: item.offset_cross,
                baseline: item.baseline,
                align_keyword: align_self_keyword_code(item.align_self.keyword)?,
                align_safe: if item.align_self.is_safe() { 1.0 } else { 0.0 },
                baseline_default: if item.align_self == AlignSelf::BASELINE { 1.0 } else { 0.0 },
                _pad1: 0.0,
            });
        }
        item_start += line.items.len();
    }
    Some((line_fields, item_fields))
}

fn output_from_lines(lines: &[FlexLine<'_>]) -> FlexAlignOutput {
    FlexAlignOutput {
        lines: lines
            .iter()
            .map(|line| FlexAlignLineOutput {
                offset_cross: line.offset_cross,
                items: line
                    .items
                    .iter()
                    .map(|item| FlexAlignItemOutput {
                        margin: item.margin,
                        offset_main: item.offset_main,
                        offset_cross: item.offset_cross,
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn size_with_main<T: Copy + Default>(dir: FlexDirection, main: T) -> Size<T> {
    if dir.is_row() { Size { width: main, height: T::default() } } else { Size { width: T::default(), height: main } }
}

fn constants_from_input(input: &FlexAlignContainerInput) -> AlgoConstants {
    let dir = input.dir;
    AlgoConstants {
        dir,
        layout_direction: input.layout_direction,
        is_row: dir.is_row(),
        is_column: dir.is_column(),
        is_wrap: input.is_wrap,
        is_wrap_reverse: input.is_wrap_reverse,
        #[cfg(feature = "flexbox_balance")]
        is_balance: false,
        #[cfg(feature = "flexbox_balance")]
        line_count: None,
        min_size: Size::NONE,
        max_size: Size::NONE,
        border: Rect::ZERO,
        content_box_inset: Rect::ZERO,
        padding_box_inset: Rect::ZERO,
        #[cfg(feature = "content_size")]
        padding: Rect::ZERO,
        scrollbar_gutter: Point::ZERO,
        #[cfg(feature = "content_size")]
        is_scroll_container: false,
        gap: size_with_main(dir, input.gap_main).with_cross(dir, input.gap_cross),
        align_items: AlignItems::NORMAL,
        align_content: input.align_content,
        justify_content: input.justify_content,
        node_outer_size: Size::NONE,
        node_inner_size: Size::NONE,
        known_main_size_is_definite: true,
        known_cross_size_is_definite: true,
        has_definite_main_size: true,
        has_definite_cross_size: true,
        container_size: input.inner_container_size,
        inner_container_size: input.inner_container_size,
    }
}

fn flex_item_from_input(input: &FlexAlignItemInput, index: usize) -> FlexItem {
    let mut size_style = Size { width: crate::style::Dimension::auto(), height: crate::style::Dimension::auto() };
    let _ = &mut size_style;
    FlexItem {
        node: NodeId::new(index as u64),
        order: index as u32,
        size: Size::NONE,
        size_style,
        min_size: Size::NONE,
        max_size: Size::NONE,
        aspect_ratio: None,
        align_self: input.align_self,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        contain: Contain::NONE,
        scrollbar_width: 0.0,
        flex_shrink: 1.0,
        flex_grow: 0.0,
        flex_basis_is_definite: true,
        resolved_minimum_main_size: 0.0,
        relative_inset: Size::ZERO,
        margin: input.margin,
        margin_is_auto: input.margin_is_auto,
        padding: Rect::ZERO,
        border: Rect::ZERO,
        flex_basis: 0.0,
        inner_flex_basis: 0.0,
        violation: 0.0,
        frozen: false,
        content_flex_fraction: 0.0,
        hypothetical_inner_size: Size::ZERO,
        hypothetical_outer_size: Size::ZERO,
        target_size: Size::ZERO,
        outer_target_size: input.outer_target_size,
        baseline: input.baseline,
        offset_main: input.offset_main,
        offset_cross: input.offset_cross,
        oof_candidates: OofCandidates::NONE,
    }
}

/// Run the actual stock alignment stages on one public input using minimal
/// `FlexLine`/`FlexItem` structures.
pub fn solve_container_stock(input: &FlexAlignContainerInput) -> FlexAlignOutput {
    if input.lines.is_empty() {
        return FlexAlignOutput { lines: Vec::new() };
    }
    let constants = constants_from_input(input);
    let mut items: Vec<FlexItem> = Vec::new();
    for line in &input.lines {
        for item in &line.items {
            let index = items.len();
            items.push(flex_item_from_input(item, index));
        }
    }
    let mut rest = items.as_mut_slice();
    let mut lines = Vec::with_capacity(input.lines.len());
    for line in &input.lines {
        let (line_items, remainder) = rest.split_at_mut(line.items.len());
        lines.push(FlexLine { items: line_items, cross_size: line.cross_size, offset_cross: 0.0 });
        rest = remainder;
    }
    super::distribute_remaining_free_space(&mut lines, &constants);
    super::resolve_cross_axis_auto_margins(&mut lines, &constants);
    super::align_flex_lines_per_align_content(&mut lines, &constants, input.total_line_cross_size);
    output_from_lines(&lines)
}

/// Run the candidate solver on one public container input, returning `None`
/// when the input is outside the prepared domain.
pub fn solve_container_research(input: &FlexAlignContainerInput) -> Option<FlexAlignOutput> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let ctx = context_from_input(input);
    let mut lines = input.lines.clone();
    let mut output = FlexAlignOutput {
        lines: input
            .lines
            .iter()
            .map(|line| FlexAlignLineOutput {
                offset_cross: 0.0,
                items: vec![
                    FlexAlignItemOutput { margin: Rect::ZERO, offset_main: 0.0, offset_cross: 0.0 };
                    line.items.len()
                ],
            })
            .collect(),
    };
    solve_container_candidate_in_place(&ctx, &mut lines, &mut output);
    Some(output)
}

/// Within-container CPU parallel formulation: independent lines are solved on
/// worker threads. Measured as a dead end (thread setup dominates per-line
/// alignment work).
pub fn solve_container_research_line_parallel(
    input: &FlexAlignContainerInput,
    threads: usize,
) -> Option<FlexAlignOutput> {
    if !input_supported(input) {
        return None;
    }
    let threads = threads.max(1).min(input.lines.len());
    if threads <= 1 || input.lines.len() <= 1 {
        return solve_container_research(input);
    }
    let ctx = context_from_input(input);
    let num_lines = input.lines.len();
    let chunk_size = num_lines.div_ceil(threads);
    let chunk_outputs: Vec<Vec<FlexAlignLineOutput>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .lines
            .chunks(chunk_size)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                scope.spawn(move || {
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(offset, line)| solve_line_candidate(&ctx, line, start + offset, num_lines))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("line worker panicked")).collect()
    });
    Some(FlexAlignOutput { lines: chunk_outputs.into_iter().flatten().collect() })
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_container_dispatch(input: &FlexAlignContainerInput) -> FlexAlignOutput {
    solve_container_research(input).unwrap_or_else(|| solve_container_stock(input))
}

/// Run the stock stage over a batch of containers.
pub fn solve_batch_stock(inputs: &[FlexAlignContainerInput]) -> Vec<FlexAlignOutput> {
    inputs.iter().map(solve_container_stock).collect()
}

/// Run the candidate solver over a batch of containers.
pub fn solve_batch_research(inputs: &[FlexAlignContainerInput]) -> Vec<Option<FlexAlignOutput>> {
    inputs.iter().map(solve_container_research).collect()
}

/// Run the research dispatch path over a batch sequentially.
pub fn solve_batch_dispatch(inputs: &[FlexAlignContainerInput]) -> Vec<FlexAlignOutput> {
    inputs.iter().map(solve_container_dispatch).collect()
}

/// Run the research dispatch path over a batch using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[FlexAlignContainerInput], threads: usize) -> Vec<FlexAlignOutput> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1).min(inputs.len());
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<FlexAlignOutput>> = vec![None; inputs.len()];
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
    input: FlexAlignContainerInput,
    supported: bool,
    output: FlexAlignOutput,
    // Stock core.
    constants: AlgoConstants,
    base_items: Vec<FlexAlignItemInput>,
    stock_items: Vec<FlexItem>,
    line_counts: Vec<usize>,
    // Candidate core.
    ctx: AlignContext,
    base_lines: Vec<FlexAlignLineInput>,
    work_lines: Vec<FlexAlignLineInput>,
}

impl PreparedContainer {
    fn new(input: &FlexAlignContainerInput) -> Self {
        let input = input.clone();
        let supported = research_supported(&input);
        let constants = constants_from_input(&input);
        let ctx = context_from_input(&input);
        let mut stock_items = Vec::new();
        let mut base_items = Vec::new();
        for line in &input.lines {
            for item in &line.items {
                let index = stock_items.len();
                stock_items.push(flex_item_from_input(item, index));
                base_items.push(*item);
            }
        }
        let line_counts = input.lines.iter().map(|line| line.items.len()).collect();
        let output = FlexAlignOutput {
            lines: input
                .lines
                .iter()
                .map(|line| FlexAlignLineOutput {
                    offset_cross: 0.0,
                    items: vec![
                        FlexAlignItemOutput { margin: Rect::ZERO, offset_main: 0.0, offset_cross: 0.0 };
                        line.items.len()
                    ],
                })
                .collect(),
        };
        let base_lines = input.lines.clone();
        let work_lines = input.lines.clone();
        Self { input, supported, output, constants, base_items, stock_items, line_counts, ctx, base_lines, work_lines }
    }

    fn reset_stock(&mut self) {
        for (item, base) in self.stock_items.iter_mut().zip(self.base_items.iter()) {
            item.margin = base.margin;
            item.offset_main = base.offset_main;
            item.offset_cross = base.offset_cross;
        }
    }

    fn solve_stock(&mut self) {
        if self.input.lines.is_empty() {
            self.output.lines.clear();
            return;
        }
        let mut rest = self.stock_items.as_mut_slice();
        let mut lines = Vec::with_capacity(self.line_counts.len());
        for (count, input_line) in self.line_counts.iter().zip(self.input.lines.iter()) {
            let (line_items, remainder) = rest.split_at_mut(*count);
            lines.push(FlexLine { items: line_items, cross_size: input_line.cross_size, offset_cross: 0.0 });
            rest = remainder;
        }
        super::distribute_remaining_free_space(&mut lines, &self.constants);
        super::resolve_cross_axis_auto_margins(&mut lines, &self.constants);
        super::align_flex_lines_per_align_content(&mut lines, &self.constants, self.input.total_line_cross_size);
        for (line, output_line) in lines.iter().zip(self.output.lines.iter_mut()) {
            output_line.offset_cross = line.offset_cross;
            for (item, output_item) in line.items.iter().zip(output_line.items.iter_mut()) {
                *output_item = FlexAlignItemOutput {
                    margin: item.margin,
                    offset_main: item.offset_main,
                    offset_cross: item.offset_cross,
                };
            }
        }
    }

    fn reset_research(&mut self) {
        for (work, base) in self.work_lines.iter_mut().zip(self.base_lines.iter()) {
            work.cross_size = base.cross_size;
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

/// Prebuilt batch of prepared alignment containers for measuring solver cores
/// without input conversion or per-call allocations.
pub struct PreparedFlexAlignBatch {
    containers: Vec<PreparedContainer>,
    supported_containers: usize,
    total_items: usize,
    total_lines: usize,
}

impl PreparedFlexAlignBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[FlexAlignContainerInput]) -> Self {
        let mut supported_containers = 0usize;
        let mut total_items = 0usize;
        let mut total_lines = 0usize;
        let containers: Vec<_> = inputs
            .iter()
            .map(|input| {
                if research_supported(input) {
                    supported_containers += 1;
                }
                total_lines += input.lines.len();
                total_items += input.lines.iter().map(|line| line.items.len()).sum::<usize>();
                PreparedContainer::new(input)
            })
            .collect();
        Self { containers, supported_containers, total_items, total_lines }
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

    /// Number of prepared lines.
    pub fn line_count(&self) -> usize {
        self.total_lines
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
                line.offset_cross = 0.0;
                for item in line.items.iter_mut() {
                    *item = FlexAlignItemOutput { margin: Rect::ZERO, offset_main: 0.0, offset_cross: 0.0 };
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
    pub fn outputs(&self) -> Vec<FlexAlignOutput> {
        self.containers.iter().map(|container| container.output.clone()).collect()
    }
}

fn internal_supported(ctx: &AlignContext, lines: &[FlexLine<'_>]) -> bool {
    let input = FlexAlignContainerInput {
        dir: ctx.dir,
        layout_direction: ctx.layout_direction,
        is_wrap_reverse: ctx.is_wrap_reverse,
        is_wrap: ctx.is_wrap,
        gap_main: ctx.gap_main,
        gap_cross: ctx.gap_cross,
        inner_container_size: ctx.inner_container_size,
        justify_content: ctx.justify_content,
        align_content: ctx.align_content,
        total_line_cross_size: ctx.total_line_cross_size,
        lines: lines
            .iter()
            .map(|line| FlexAlignLineInput {
                cross_size: line.cross_size,
                items: line.items.iter().map(prepared_item_from_flex_item).collect(),
            })
            .collect(),
    };
    input_supported(&input)
}

fn context_from_constants(constants: &AlgoConstants) -> AlignContext {
    AlignContext {
        dir: constants.dir,
        layout_direction: constants.layout_direction,
        is_wrap_reverse: constants.is_wrap_reverse,
        is_wrap: constants.is_wrap,
        gap_main: constants.gap.main(constants.dir),
        gap_cross: constants.gap.cross(constants.dir),
        inner_container_size: constants.inner_container_size,
        justify_content: constants.justify_content,
        align_content: constants.align_content,
        total_line_cross_size: 0.0,
    }
}

/// Candidate hook for `distribute_remaining_free_space` plus
/// `resolve_cross_axis_auto_margins`/`align_flex_items_along_cross_axis`.
pub(super) fn try_solve_main_and_cross_alignment(flex_lines: &mut [FlexLine<'_>], constants: &AlgoConstants) -> bool {
    let ctx = context_from_constants(constants);
    if !internal_supported(&ctx, flex_lines) {
        return false;
    }
    let mut work: Vec<FlexAlignLineInput> = flex_lines
        .iter()
        .map(|line| FlexAlignLineInput {
            cross_size: line.cross_size,
            items: line.items.iter().map(prepared_item_from_flex_item).collect(),
        })
        .collect();
    let mut outputs: Vec<FlexAlignLineOutput> = work
        .iter()
        .map(|line| FlexAlignLineOutput {
            offset_cross: 0.0,
            items: vec![
                FlexAlignItemOutput { margin: Rect::ZERO, offset_main: 0.0, offset_cross: 0.0 };
                line.items.len()
            ],
        })
        .collect();
    for (line, output) in work.iter_mut().zip(outputs.iter_mut()) {
        solve_line_main_cross_into(&ctx, line, output);
    }
    for (line, output) in flex_lines.iter_mut().zip(outputs.iter()) {
        for (item, out) in line.items.iter_mut().zip(output.items.iter()) {
            item.margin = out.margin;
            item.offset_main = out.offset_main;
            item.offset_cross = out.offset_cross;
        }
    }
    true
}

/// Candidate hook for `align_flex_lines_per_align_content`.
pub(super) fn try_solve_align_content(
    flex_lines: &mut [FlexLine<'_>],
    constants: &AlgoConstants,
    total_line_cross_size: f32,
) -> bool {
    let mut ctx = context_from_constants(constants);
    ctx.total_line_cross_size = total_line_cross_size;
    if !internal_supported(&ctx, flex_lines) {
        return false;
    }
    let num_lines = flex_lines.len();
    for (line_index, line) in flex_lines.iter_mut().enumerate() {
        record_candidate_call();
        line.offset_cross = line_offset_cross(&ctx, line_index, num_lines);
    }
    true
}
