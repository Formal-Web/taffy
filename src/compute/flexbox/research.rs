//! Research harness for CSS Flexbox 9.7 flexible-length resolution.
//!
//! The public input and output types let tests and benchmarks run the stock
//! implementation and candidate solvers on identical inputs, back to back. The
//! one-pass candidate implements the `FlexOnePass.tla` refinement for growing lines
//! with no margins or gaps and flex grow factors >= 1; other lines fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::{AlgoConstants, FlexItem, FlexLine, resolve_flexible_lengths, sum_axis_gaps};
use crate::geometry::{Point, Rect, Size};
use crate::style::{AlignContent, AlignItems, Contain, Dimension, Direction, FlexDirection, JustifyContent, Overflow};
use crate::tree::{NodeId, OofCandidates};
use crate::util::MaybeMath;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// The inputs to CSS Flexbox 9.7 flexible-length resolution for one flex line.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexLineInput {
    /// The flex direction of the container (sets the main axis).
    pub dir: FlexDirection,
    /// The main-axis gap between items, if the container has a gap.
    pub gap_main: f32,
    /// The container's inner main size.
    pub inner_main_size: Option<f32>,
    /// The flex items on the line, in order.
    pub items: Vec<FlexItemInput>,
}

/// The inputs for one flex item at the flexible-length stage.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexItemInput {
    /// The item's flex base size.
    pub flex_basis: f32,
    /// The item's inner flex base size.
    pub inner_flex_basis: f32,
    /// The item's flex grow factor.
    pub flex_grow: f32,
    /// The item's flex shrink factor.
    pub flex_shrink: f32,
    /// The item's resolved minimum main size.
    pub min_main: f32,
    /// The item's maximum main size, if any.
    pub max_main: Option<f32>,
    /// The total main-axis margin of the item.
    pub margin_main: f32,
    /// The item's hypothetical inner main size.
    pub hypothetical_inner_main: f32,
    /// The item's hypothetical outer main size.
    pub hypothetical_outer_main: f32,
}

/// The observable outputs of flexible-length resolution for one flex item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexItemOutput {
    /// The item's resolved target main size.
    pub target_main: f32,
    /// The item's resolved outer target main size.
    pub outer_target_main: f32,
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
    /// Whether the current thread records flex lines passed to the stage.
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Lines recorded on the current thread while capture is active.
    static CAPTURED_LINES: RefCell<Vec<FlexLineInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording flex-line inputs passed to `resolve_flexible_lengths` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_LINES.with(|lines| lines.borrow_mut().clear());
}

/// Stop recording and return the lines captured since [`start_capture`].
pub fn stop_capture() -> Vec<FlexLineInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_LINES.with(|lines| lines.borrow_mut().drain(..).collect())
}

/// Record a line if capture is active on this thread.
pub(super) fn capture_line(line: &FlexLine, constants: &AlgoConstants) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    let input = line_input_from_line(line, constants);
    CAPTURED_LINES.with(|lines| lines.borrow_mut().push(input));
}

/// Convert internal line state into the public stage input.
fn line_input_from_line(line: &FlexLine, constants: &AlgoConstants) -> FlexLineInput {
    let dir = constants.dir;
    let items = line
        .items
        .iter()
        .map(|item| FlexItemInput {
            flex_basis: item.flex_basis,
            inner_flex_basis: item.inner_flex_basis,
            flex_grow: item.flex_grow,
            flex_shrink: item.flex_shrink,
            min_main: item.resolved_minimum_main_size,
            max_main: item.max_size.main(dir),
            margin_main: item.margin.main_axis_sum(dir),
            hypothetical_inner_main: item.hypothetical_inner_size.main(dir),
            hypothetical_outer_main: item.hypothetical_outer_size.main(dir),
        })
        .collect();
    FlexLineInput {
        dir,
        gap_main: constants.gap.main(dir),
        inner_main_size: constants.node_inner_size.main(dir),
        items,
    }
}

/// Build a `Size<T>` with the main axis set and the cross axis defaulted.
fn size_with_main<T: Copy + Default>(dir: FlexDirection, main: T) -> Size<T> {
    if dir.is_row() { Size { width: main, height: T::default() } } else { Size { width: T::default(), height: main } }
}

/// Build the internal constants needed by the flexible-length stage.
fn constants_from_input(input: &FlexLineInput) -> AlgoConstants {
    let dir = input.dir;
    let gap = size_with_main(dir, input.gap_main);
    let node_inner_size = size_with_main::<Option<f32>>(dir, input.inner_main_size);
    AlgoConstants {
        dir,
        layout_direction: Direction::Ltr,
        is_row: dir.is_row(),
        is_column: dir.is_column(),
        is_wrap: false,
        is_wrap_reverse: false,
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
        gap,
        align_items: AlignItems::NORMAL,
        align_content: AlignContent::NORMAL,
        justify_content: JustifyContent::NORMAL,
        node_outer_size: Size::NONE,
        node_inner_size,
        known_main_size_is_definite: true,
        known_cross_size_is_definite: true,
        has_definite_main_size: input.inner_main_size.is_some(),
        has_definite_cross_size: false,
        container_size: Size::ZERO,
        inner_container_size: Size::ZERO,
    }
}

/// Build internal flex items for the public input.
fn items_from_input(input: &FlexLineInput) -> Vec<FlexItem> {
    input
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let dir = input.dir;
            let margin = if dir.is_row() {
                Rect { left: item.margin_main, right: 0.0, top: 0.0, bottom: 0.0 }
            } else {
                Rect { left: 0.0, right: 0.0, top: item.margin_main, bottom: 0.0 }
            };
            FlexItem {
                node: NodeId::new(index as u64),
                order: index as u32,
                size: Size::NONE,
                size_style: Size { width: Dimension::auto(), height: Dimension::auto() },
                min_size: Size::NONE,
                max_size: size_with_main::<Option<f32>>(dir, item.max_main),
                aspect_ratio: None,
                align_self: AlignItems::NORMAL,
                overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
                contain: Contain::NONE,
                scrollbar_width: 0.0,
                flex_shrink: item.flex_shrink,
                flex_grow: item.flex_grow,
                flex_basis_is_definite: false,
                resolved_minimum_main_size: item.min_main,
                relative_inset: Size::ZERO,
                margin,
                margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
                padding: Rect::ZERO,
                border: Rect::ZERO,
                flex_basis: item.flex_basis,
                inner_flex_basis: item.inner_flex_basis,
                violation: 0.0,
                frozen: false,
                content_flex_fraction: 0.0,
                hypothetical_inner_size: size_with_main(dir, item.hypothetical_inner_main),
                hypothetical_outer_size: size_with_main(dir, item.hypothetical_outer_main),
                target_size: Size::ZERO,
                outer_target_size: Size::ZERO,
                baseline: 0.0,
                offset_main: 0.0,
                offset_cross: 0.0,
                oof_candidates: OofCandidates::NONE,
            }
        })
        .collect()
}

/// Clamp a proposed main size the same way the stock stage does.
fn clamp_main(value: f32, item: &FlexItem, dir: FlexDirection) -> f32 {
    let min = Some(item.resolved_minimum_main_size);
    let max = item.max_size.main(dir);
    value.maybe_clamp(min, max).max(0.0)
}

/// Extract the observable outputs of the stage from internal items.
fn outputs_from_items(items: &[FlexItem], dir: FlexDirection) -> Vec<FlexItemOutput> {
    items
        .iter()
        .map(|item| FlexItemOutput {
            target_main: item.target_size.main(dir),
            outer_target_main: item.outer_target_size.main(dir),
        })
        .collect()
}

/// Run the stock flexible-length stage on one public input.
pub fn solve_line_stock(input: &FlexLineInput) -> Vec<FlexItemOutput> {
    let constants = constants_from_input(input);
    let mut items = items_from_input(input);
    {
        let mut line = FlexLine { items: &mut items, cross_size: 0.0, offset_cross: 0.0 };
        resolve_flexible_lengths(&mut line, &constants);
    }
    outputs_from_items(&items, input.dir)
}

/// Run the one-pass candidate on one public input, returning `None` when unsupported.
pub fn solve_line_onepass(input: &FlexLineInput) -> Option<Vec<FlexItemOutput>> {
    let constants = constants_from_input(input);
    let mut items = items_from_input(input);
    let handled = {
        let mut line = FlexLine { items: &mut items, cross_size: 0.0, offset_cross: 0.0 };
        try_resolve_flexible_lengths_onepass(&mut line, &constants)
    };
    if handled { Some(outputs_from_items(&items, input.dir)) } else { None }
}

/// Clamp a proposed main size for a public item input.
fn clamp_input(value: f32, item: &FlexItemInput) -> f32 {
    let mut result = value.max(item.min_main);
    if let Some(max) = item.max_main {
        result = result.min(max);
    }
    result.max(0.0)
}

/// Collect breakpoint events directly from public item inputs.
fn collect_events_public(
    items: &[FlexItemInput],
    dir: FlexDirection,
    out: &mut [BreakpointEvent],
) -> (f32, f32, i32, usize) {
    let mut initial_total = 0.0f32;
    let mut initial_slope = 0.0f32;
    let mut initial_active = 0i32;
    let mut len = 0usize;
    for item in items.iter() {
        let basis = item.flex_basis;
        let grow = item.flex_grow;
        let lo = item.min_main;
        let hi = item.max_main;
        initial_total += clamp_input(basis, item);
        let below_max_at_zero = match hi {
            Some(max) => basis < max,
            None => true,
        };
        if basis >= lo && below_max_at_zero {
            initial_slope += grow;
            initial_active += 1;
        }
        if basis < lo {
            let position = (lo - basis) / grow;
            if position.is_finite() && position >= 0.0 {
                out[len] = BreakpointEvent { position, slope_delta: grow, active_delta: 1 };
                len += 1;
            }
        }
        if let Some(max) = hi
            && basis < max
        {
            let position = (max - basis) / grow;
            if position.is_finite() && position >= 0.0 {
                out[len] = BreakpointEvent { position, slope_delta: -grow, active_delta: -1 };
                len += 1;
            }
        }
    }
    let _ = dir;
    (initial_total, initial_slope, initial_active, len)
}

/// Run the one-pass candidate with CPU parallelism inside one line: chunks
/// collect breakpoint events and produce final outputs in parallel, while
/// the event sort and sweep stay serial.
pub fn solve_line_onepass_within_unit_parallel(input: &FlexLineInput, threads: usize) -> Option<Vec<FlexItemOutput>> {
    if !onepass_supported(input) {
        return None;
    }
    if input.items.is_empty() {
        return Some(Vec::new());
    }
    let dir = input.dir;
    let inner_main_size = input.inner_main_size.unwrap_or(0.0);
    let threads = threads.max(1).min(input.items.len());
    let chunk_size = input.items.len().div_ceil(threads);

    let partials: Vec<(f32, f32, i32, Vec<BreakpointEvent>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .items
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut events =
                        vec![BreakpointEvent { position: 0.0, slope_delta: 0.0, active_delta: 0 }; chunk.len() * 2];
                    let (total, slope, active, len) = collect_events_public(chunk, dir, &mut events);
                    events.truncate(len);
                    (total, slope, active, events)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-line worker panicked")).collect()
    });

    let mut initial_total = 0.0f32;
    let mut initial_slope = 0.0f32;
    let mut initial_active = 0i32;
    let mut events = Vec::new();
    for (total, slope, active, mut chunk_events) in partials {
        initial_total += total;
        initial_slope += slope;
        initial_active += active;
        events.append(&mut chunk_events);
    }
    let lambda = select_lambda(inner_main_size, initial_total, initial_slope, initial_active, &mut events)?;

    let chunk_outputs: Vec<Vec<FlexItemOutput>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .items
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|item| {
                            let target = clamp_input(item.flex_basis + lambda * item.flex_grow, item);
                            FlexItemOutput { target_main: target, outer_target_main: target }
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-line output worker panicked")).collect()
    });
    Some(chunk_outputs.into_iter().flatten().collect())
}

/// Run the research dispatch path (one-pass when supported, stock otherwise).
pub fn solve_line_research(input: &FlexLineInput) -> Vec<FlexItemOutput> {
    let constants = constants_from_input(input);
    let mut items = items_from_input(input);
    {
        let mut line = FlexLine { items: &mut items, cross_size: 0.0, offset_cross: 0.0 };
        if !try_resolve_flexible_lengths_onepass(&mut line, &constants) {
            resolve_flexible_lengths(&mut line, &constants);
        }
    }
    outputs_from_items(&items, input.dir)
}

/// Whether the one-pass candidate supports this line.
pub fn onepass_supported(input: &FlexLineInput) -> bool {
    let constants = constants_from_input(input);
    let mut items = items_from_input(input);
    let line = FlexLine { items: &mut items, cross_size: 0.0, offset_cross: 0.0 };
    onepass_line_supported(&line, &constants)
}

/// Run the stock stage over a batch of lines sequentially.
pub fn solve_batch_stock(inputs: &[FlexLineInput]) -> Vec<Vec<FlexItemOutput>> {
    inputs.iter().map(solve_line_stock).collect()
}

/// Run the one-pass candidate over a batch of lines, with a per-line option.
pub fn solve_batch_onepass(inputs: &[FlexLineInput]) -> Vec<Option<Vec<FlexItemOutput>>> {
    inputs.iter().map(solve_line_onepass).collect()
}

/// Run the research dispatch path over a batch of lines sequentially.
pub fn solve_batch_research(inputs: &[FlexLineInput]) -> Vec<Vec<FlexItemOutput>> {
    inputs.iter().map(solve_line_research).collect()
}

/// Run the research dispatch path over a batch of lines using up to `threads` CPU threads.
pub fn solve_batch_research_parallel(inputs: &[FlexLineInput], threads: usize) -> Vec<Vec<FlexItemOutput>> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1);
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<Vec<FlexItemOutput>>> = vec![None; inputs.len()];
    std::thread::scope(|scope| {
        for (input_chunk, output_chunk) in inputs.chunks(chunk_size).zip(results.chunks_mut(chunk_size)) {
            scope.spawn(move || {
                for (input, slot) in input_chunk.iter().zip(output_chunk.iter_mut()) {
                    *slot = Some(solve_line_research(input));
                }
            });
        }
    });
    results.into_iter().map(|result| result.expect("parallel solve fills every result slot")).collect()
}

/// Largest flex-grow total the one-pass solver accepts. Beyond this, f32
/// accumulation can lose small grow factors to cancellation (for example
/// `1e8 + 1 - 1e8 == 0`), so those lines fall back to stock.
const MAX_SUPPORTED_GROW_TOTAL: f32 = 1e6;

/// The candidate's greedy-lambda domain check.
fn onepass_line_supported(line: &FlexLine, constants: &AlgoConstants) -> bool {
    let dir = constants.dir;
    if constants.gap.main(dir) != 0.0 {
        return false;
    }
    let inner_main_size = match constants.node_inner_size.main(dir) {
        Some(value) if value.is_finite() && value >= 0.0 => value,
        _ => return false,
    };

    // Compute the same total as the stock step 1 and require the growing case.
    let total_hypothetical_outer_main_size =
        line.items.iter().map(|child| child.hypothetical_outer_size.main(dir)).sum::<f32>();
    let used_flex_factor =
        sum_axis_gaps(constants.gap.main(dir), line.items.len()) + total_hypothetical_outer_main_size;
    if !used_flex_factor.is_finite() || used_flex_factor >= inner_main_size {
        return false;
    }

    let mut total_grow = 0.0f32;
    for item in line.items.iter() {
        let lo = item.resolved_minimum_main_size;
        let hi = item.max_size.main(dir);
        if item.margin.main_axis_sum(dir) != 0.0 {
            return false;
        }
        if !item.flex_basis.is_finite() || !item.flex_grow.is_finite() || item.flex_grow < 1.0 {
            return false;
        }
        total_grow += item.flex_grow;
        if !total_grow.is_finite() || total_grow > MAX_SUPPORTED_GROW_TOTAL {
            return false;
        }
        if !lo.is_finite() || lo < 0.0 {
            return false;
        }
        if let Some(hi_value) = hi
            && (!hi_value.is_finite() || hi_value < lo)
        {
            return false;
        }
        let hypothetical_inner = item.hypothetical_inner_size.main(dir);
        let hypothetical_outer = item.hypothetical_outer_size.main(dir);
        if !hypothetical_inner.is_finite() || !hypothetical_outer.is_finite() {
            return false;
        }
        if clamp_main(item.flex_basis, item, dir) != hypothetical_inner
            || hypothetical_outer != hypothetical_inner + item.margin.main_axis_sum(dir)
        {
            return false;
        }
    }
    true
}

/// A breakpoint at which the line's total size slope changes.
#[derive(Clone, Copy)]
struct BreakpointEvent {
    /// The lambda value at which the event occurs.
    position: f32,
    /// The change in total size slope at this breakpoint.
    slope_delta: f32,
    /// The change in the number of items currently growing at this breakpoint.
    active_delta: i32,
}

/// Capacity of the stack event buffer for small lines.
const STACK_EVENT_CAPACITY: usize = 128;

/// Collect the line's initial total/slope and the breakpoint events.
///
/// Returns `(initial_total, initial_slope, initial_active, event_count)`. The
/// caller provides an output slice of at least `2 * items.len()` events.
fn collect_events(items: &[FlexItem], dir: FlexDirection, out: &mut [BreakpointEvent]) -> (f32, f32, i32, usize) {
    let mut initial_total = 0.0f32;
    let mut initial_slope = 0.0f32;
    let mut initial_active = 0i32;
    let mut len = 0usize;
    for item in items.iter() {
        let basis = item.flex_basis;
        let grow = item.flex_grow;
        let lo = item.resolved_minimum_main_size;
        let hi = item.max_size.main(dir);
        initial_total += clamp_main(basis, item, dir);
        let below_max_at_zero = hi.is_none_or(|hi_value| basis < hi_value);
        if basis >= lo && below_max_at_zero {
            initial_slope += grow;
            initial_active += 1;
        }
        if basis < lo {
            let position = (lo - basis) / grow;
            if position.is_finite() && position >= 0.0 {
                out[len] = BreakpointEvent { position, slope_delta: grow, active_delta: 1 };
                len += 1;
            }
        }
        if let Some(hi_value) = hi
            && basis < hi_value
        {
            let position = (hi_value - basis) / grow;
            if position.is_finite() && position >= 0.0 {
                out[len] = BreakpointEvent { position, slope_delta: -grow, active_delta: -1 };
                len += 1;
            }
        }
    }
    (initial_total, initial_slope, initial_active, len)
}

/// Sweep the sorted breakpoint events to find the largest fitting breakpoint
/// and solve for the shared growth lambda in O(n log n) time.
fn select_lambda(
    inner_main_size: f32,
    initial_total: f32,
    initial_slope: f32,
    initial_active: i32,
    events: &mut [BreakpointEvent],
) -> Option<f32> {
    events.sort_by(|left, right| left.position.partial_cmp(&right.position).unwrap_or(std::cmp::Ordering::Equal));

    let mut previous_position = 0.0f32;
    let mut current_total = initial_total;
    let mut current_slope = initial_slope;
    let mut current_active = initial_active;
    let mut selected = 0.0f32;
    let mut selected_total = initial_total;
    let mut selected_slope = initial_slope;
    let mut selected_active = initial_active;

    let mut event_index = 0usize;
    while event_index < events.len() {
        let position = events[event_index].position;
        let total_at_position = current_total + current_slope * (position - previous_position);
        let mut slope_delta = 0.0f32;
        let mut active_delta = 0i32;
        while event_index < events.len() && events[event_index].position == position {
            slope_delta += events[event_index].slope_delta;
            active_delta += events[event_index].active_delta;
            event_index += 1;
        }
        let slope_after = current_slope + slope_delta;
        let active_after = current_active + active_delta;
        if total_at_position <= inner_main_size {
            selected = position;
            selected_total = total_at_position;
            selected_slope = slope_after;
            selected_active = active_after;
            current_total = total_at_position;
            current_slope = slope_after;
            current_active = active_after;
            previous_position = position;
        } else {
            return Some(if current_active > 0 {
                previous_position + (inner_main_size - current_total) / current_slope
            } else {
                previous_position
            });
        }
    }

    Some(if selected_active > 0 { selected + (inner_main_size - selected_total) / selected_slope } else { selected })
}

/// Reusable breakpoint-event scratch storage.
struct SweepScratch {
    /// Stack storage for small lines.
    stack_events: [BreakpointEvent; STACK_EVENT_CAPACITY],
    /// Heap storage for lines with more than `STACK_EVENT_CAPACITY` events.
    heap_events: Vec<BreakpointEvent>,
}

impl SweepScratch {
    /// Create empty scratch storage without allocating.
    const fn new() -> Self {
        Self {
            stack_events: [BreakpointEvent { position: 0.0, slope_delta: 0.0, active_delta: 0 }; STACK_EVENT_CAPACITY],
            heap_events: Vec::new(),
        }
    }
}

/// One-pass candidate solver derived from `FlexOnePass.tla`.
pub(super) fn try_resolve_flexible_lengths_onepass(line: &mut FlexLine, constants: &AlgoConstants) -> bool {
    let mut scratch = SweepScratch::new();
    try_resolve_flexible_lengths_onepass_with_scratch(line, constants, &mut scratch)
}

/// One-pass candidate solver using caller-provided scratch storage.
fn try_resolve_flexible_lengths_onepass_with_scratch(
    line: &mut FlexLine,
    constants: &AlgoConstants,
    scratch: &mut SweepScratch,
) -> bool {
    record_candidate_call();
    if !onepass_line_supported(line, constants) {
        return false;
    }
    let dir = constants.dir;
    let inner_main_size = constants.node_inner_size.main(dir).unwrap_or(0.0);
    let items: &[FlexItem] = line.items;
    let max_events = items.len() * 2;

    let lambda = if max_events <= STACK_EVENT_CAPACITY {
        let (initial_total, initial_slope, initial_active, len) = collect_events(items, dir, &mut scratch.stack_events);
        match select_lambda(
            inner_main_size,
            initial_total,
            initial_slope,
            initial_active,
            &mut scratch.stack_events[..len],
        ) {
            Some(lambda) => lambda,
            None => return false,
        }
    } else {
        if scratch.heap_events.len() < max_events {
            scratch
                .heap_events
                .resize(max_events, BreakpointEvent { position: 0.0, slope_delta: 0.0, active_delta: 0 });
        }
        let (initial_total, initial_slope, initial_active, len) =
            collect_events(items, dir, &mut scratch.heap_events[..max_events]);
        match select_lambda(
            inner_main_size,
            initial_total,
            initial_slope,
            initial_active,
            &mut scratch.heap_events[..len],
        ) {
            Some(lambda) => lambda,
            None => return false,
        }
    };

    for item in line.items.iter_mut() {
        let target = clamp_main(item.flex_basis + lambda * item.flex_grow, item, dir);
        item.target_size.set_main(dir, target);
        item.outer_target_size.set_main(dir, target);
        item.violation = 0.0;
        item.frozen = true;
    }
    true
}

/// One prepared flex line for core-algorithm measurements.
struct PreparedFlexLine {
    /// The internal flex items for the line.
    items: Vec<FlexItem>,
    /// The constants the stage reads.
    constants: AlgoConstants,
    /// Whether the one-pass candidate supports this line.
    supported: bool,
}

/// Prebuilt batch of flex lines for measuring the solver core without input
/// conversion or per-call allocations.
pub struct PreparedFlexBatch {
    /// The prepared lines.
    lines: Vec<PreparedFlexLine>,
    /// Scratch reused across lines.
    scratch: SweepScratch,
    /// Number of lines the one-pass candidate supports.
    supported_count: usize,
}

impl PreparedFlexBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[FlexLineInput]) -> Self {
        let mut supported_count = 0usize;
        let lines = inputs
            .iter()
            .map(|input| {
                let constants = constants_from_input(input);
                let mut items = items_from_input(input);
                let supported = {
                    let line = FlexLine { items: &mut items, cross_size: 0.0, offset_cross: 0.0 };
                    onepass_line_supported(&line, &constants)
                };
                if supported {
                    supported_count += 1;
                }
                PreparedFlexLine { items, constants, supported }
            })
            .collect();
        Self { lines, scratch: SweepScratch::new(), supported_count }
    }

    /// Number of prepared lines.
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Whether the batch contains no lines.
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Number of lines supported by the one-pass candidate.
    pub fn supported_count(&self) -> usize {
        self.supported_count
    }

    /// Reset the mutable stage outputs of every line to their initial state.
    pub fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            let dir = line.constants.dir;
            for item in line.items.iter_mut() {
                item.target_size.set_main(dir, 0.0);
                item.outer_target_size.set_main(dir, 0.0);
                item.violation = 0.0;
                item.frozen = false;
            }
        }
    }

    /// Solve every line with the stock implementation.
    pub fn solve_stock(&mut self) {
        for line in self.lines.iter_mut() {
            let PreparedFlexLine { items, constants, .. } = line;
            let mut flex_line = FlexLine { items, cross_size: 0.0, offset_cross: 0.0 };
            resolve_flexible_lengths(&mut flex_line, constants);
        }
    }

    /// Solve every line with the research dispatch path (one-pass with stock fallback).
    pub fn solve_research(&mut self) {
        let PreparedFlexBatch { lines, scratch, .. } = self;
        for line in lines.iter_mut() {
            let PreparedFlexLine { items, constants, supported } = line;
            let mut flex_line = FlexLine { items, cross_size: 0.0, offset_cross: 0.0 };
            if !*supported || !try_resolve_flexible_lengths_onepass_with_scratch(&mut flex_line, constants, scratch) {
                resolve_flexible_lengths(&mut flex_line, constants);
            }
        }
    }

    /// Collect the observable outputs of every line.
    pub fn outputs(&self) -> Vec<Vec<FlexItemOutput>> {
        self.lines.iter().map(|line| outputs_from_items(&line.items, line.constants.dir)).collect()
    }
}
