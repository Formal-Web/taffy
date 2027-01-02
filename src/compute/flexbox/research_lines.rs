//! Research harness for CSS Flexbox §9.3 flex line collection
//! (`collect_flex_lines`) on prepared item hypothetical outer main sizes.
//! Items are already measured, so the stage only resolves the effective line
//! break constraint and partitions the items into contiguous lines. Inputs
//! outside the finite prepared domain fall back to the stock stage.

use super::{AlgoConstants, FlexItem, FlexLine, collect_flex_lines};
use crate::geometry::{Point, Rect, Size};
use crate::style::{
    AlignContent, AlignItems, AvailableSpace, Contain, Dimension, Direction, FlexDirection, JustifyContent, Overflow,
};
use crate::style_helpers::TaffyMaxContent;
use crate::tree::{NodeId, OofCandidates};
use crate::util::MaybeMath;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// Prepared inputs for collecting one flex container's items into lines.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexLinesContainerInput {
    /// The container's flex direction.
    pub dir: FlexDirection,
    /// Whether wrapping is enabled (`flex-wrap: wrap` or `wrap-reverse`).
    pub is_wrap: bool,
    /// Whether the container's known main size is definite.
    pub known_main_size_is_definite: bool,
    /// Whether the container has a definite main size before content sizing.
    pub has_definite_main_size: bool,
    /// The container's available main-axis space.
    pub available_space_main: AvailableSpace,
    /// The container's resolved minimum main size, if any.
    pub min_size_main: Option<f32>,
    /// The container's resolved maximum main size, if any.
    pub max_size_main: Option<f32>,
    /// The main-axis gap between items.
    pub gap_main: f32,
    /// Each item's hypothetical outer main size, in document order.
    pub item_hypothetical_outer_main: Vec<f32>,
}

/// The observable line partition of one flex container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlexLinesOutput {
    /// Number of items in each collected line, in order.
    pub line_item_counts: Vec<usize>,
}

/// The resolved line-break mode of one container.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LineBreakMode {
    /// All items belong to one line (single-line, max-content, or indefinite).
    SingleLine,
    /// Every item is placed in its own line (min-content).
    EachItem,
    /// Greedy wrapping against a definite main-axis limit.
    Definite(f32),
}

/// Scalar fields packed for the GPU line-collection kernels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuFlexLinesFields {
    pub(crate) mode_code: f32,
    pub(crate) limit: f32,
    pub(crate) gap: f32,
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
    /// Whether the current thread records containers passed to line collection.
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Containers recorded on the current thread while capture is active.
    static CAPTURED_CONTAINERS: RefCell<Vec<FlexLinesContainerInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording line-collection inputs on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().clear());
}

/// Stop recording and return the containers captured since [`start_capture`].
pub fn stop_capture() -> Vec<FlexLinesContainerInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().drain(..).collect())
}

fn container_input_from_internal(
    constants: &AlgoConstants,
    available_space: Size<AvailableSpace>,
    flex_items: &[FlexItem],
) -> FlexLinesContainerInput {
    let dir = constants.dir;
    FlexLinesContainerInput {
        dir,
        is_wrap: constants.is_wrap,
        known_main_size_is_definite: constants.known_main_size_is_definite,
        has_definite_main_size: constants.has_definite_main_size,
        available_space_main: available_space.main(dir),
        min_size_main: constants.min_size.main(dir),
        max_size_main: constants.max_size.main(dir),
        gap_main: constants.gap.main(dir),
        item_hypothetical_outer_main: flex_items.iter().map(|item| item.hypothetical_outer_size.main(dir)).collect(),
    }
}

/// Try the candidate at the integration seam, capturing the prepared input
/// whenever capture is active. Returns the lines on success.
pub(super) fn try_collect_flex_lines<'a>(
    constants: &AlgoConstants,
    available_space: Size<AvailableSpace>,
    flex_items: &'a mut Vec<FlexItem>,
) -> Option<Vec<FlexLine<'a>>> {
    let input = container_input_from_internal(constants, available_space, flex_items.as_slice());
    if CAPTURE_ACTIVE.with(|active| active.get()) {
        CAPTURED_CONTAINERS.with(|containers| containers.borrow_mut().push(input.clone()));
    }
    let counts = solve_container_research(&input)?.line_item_counts;
    let mut lines = Vec::with_capacity(counts.len());
    let mut rest = flex_items.as_mut_slice();
    for count in counts {
        let (line_items, remainder) = rest.split_at_mut(count);
        lines.push(FlexLine { items: line_items, cross_size: 0.0, offset_cross: 0.0 });
        rest = remainder;
    }
    debug_assert!(rest.is_empty());
    Some(lines)
}

fn available_space_supported(space: AvailableSpace) -> bool {
    match space {
        AvailableSpace::Definite(value) => value.is_finite(),
        AvailableSpace::MinContent | AvailableSpace::MaxContent => true,
    }
}

fn fields_supported(input: &FlexLinesContainerInput) -> bool {
    !input.item_hypothetical_outer_main.is_empty()
        && available_space_supported(input.available_space_main)
        && input.min_size_main.is_none_or(|value| value.is_finite())
        && input.max_size_main.is_none_or(|value| value.is_finite())
        && input.gap_main.is_finite()
        && input.item_hypothetical_outer_main.iter().all(|value| value.is_finite())
}

/// Whether a public container input is in the candidate's prepared domain.
pub fn research_supported(input: &FlexLinesContainerInput) -> bool {
    fields_supported(input)
}

/// Resolve the effective line-break mode from the container fields.
pub(crate) fn line_break_mode(input: &FlexLinesContainerInput) -> Option<LineBreakMode> {
    if !fields_supported(input) {
        return None;
    }
    if !input.is_wrap || !input.known_main_size_is_definite {
        return Some(LineBreakMode::SingleLine);
    }
    let available = if let Some(max_size) = input.max_size_main {
        let available = input.available_space_main.into_option().unwrap_or(max_size);
        let available = if input.has_definite_main_size { available } else { available.min(max_size) };
        available.maybe_max(input.min_size_main)
    } else if !input.dir.is_row() && !input.has_definite_main_size && input.available_space_main.is_definite() {
        return Some(LineBreakMode::SingleLine);
    } else {
        match input.available_space_main {
            AvailableSpace::Definite(value) => value,
            AvailableSpace::MaxContent => return Some(LineBreakMode::SingleLine),
            AvailableSpace::MinContent => return Some(LineBreakMode::EachItem),
        }
    };
    Some(LineBreakMode::Definite(available))
}

fn mode_code(mode: LineBreakMode) -> f32 {
    match mode {
        LineBreakMode::SingleLine => 0.0,
        LineBreakMode::EachItem => 1.0,
        LineBreakMode::Definite(_) => 2.0,
    }
}

/// Extract the scalar fields packed for GPU kernels, or `None` outside the domain.
#[allow(dead_code)]
pub(crate) fn gpu_fields(input: &FlexLinesContainerInput) -> Option<GpuFlexLinesFields> {
    let mode = line_break_mode(input)?;
    let limit = match mode {
        LineBreakMode::Definite(limit) => limit,
        _ => 0.0,
    };
    Some(GpuFlexLinesFields { mode_code: mode_code(mode), limit, gap: input.gap_main })
}

/// Build the prepared arguments for Taffy's stock line-collection stage.
fn stock_parts(input: &FlexLinesContainerInput) -> (AlgoConstants, Size<AvailableSpace>, Vec<FlexItem>) {
    let dir = input.dir;
    let constants = AlgoConstants {
        dir,
        layout_direction: Direction::Ltr,
        is_row: dir.is_row(),
        is_column: dir.is_column(),
        is_wrap: input.is_wrap,
        is_wrap_reverse: false,
        #[cfg(feature = "flexbox_balance")]
        is_balance: false,
        #[cfg(feature = "flexbox_balance")]
        line_count: None,
        min_size: size_with_main(dir, input.min_size_main),
        max_size: size_with_main(dir, input.max_size_main),
        border: Rect::ZERO,
        content_box_inset: Rect::ZERO,
        padding_box_inset: Rect::ZERO,
        #[cfg(feature = "content_size")]
        padding: Rect::ZERO,
        scrollbar_gutter: Point::ZERO,
        #[cfg(feature = "content_size")]
        is_scroll_container: false,
        gap: size_with_main(dir, input.gap_main),
        align_items: AlignItems::NORMAL,
        align_content: AlignContent::NORMAL,
        justify_content: JustifyContent::NORMAL,
        node_outer_size: Size::NONE,
        node_inner_size: Size::NONE,
        known_main_size_is_definite: input.known_main_size_is_definite,
        known_cross_size_is_definite: false,
        has_definite_main_size: input.has_definite_main_size,
        has_definite_cross_size: false,
        container_size: Size::ZERO,
        inner_container_size: Size::ZERO,
    };
    let available_space = Size::MAX_CONTENT.with_main(dir, input.available_space_main);
    let items: Vec<FlexItem> = input
        .item_hypothetical_outer_main
        .iter()
        .enumerate()
        .map(|(index, &outer_main)| FlexItem {
            node: NodeId::new(index as u64),
            order: index as u32,
            size: Size::NONE,
            size_style: Size { width: Dimension::auto(), height: Dimension::auto() },
            min_size: Size::NONE,
            max_size: Size::NONE,
            aspect_ratio: None,
            align_self: AlignItems::NORMAL,
            overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
            contain: Contain::NONE,
            scrollbar_width: 0.0,
            flex_shrink: 1.0,
            flex_grow: 0.0,
            flex_basis_is_definite: false,
            resolved_minimum_main_size: 0.0,
            relative_inset: Size::ZERO,
            margin: Rect::ZERO,
            margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
            padding: Rect::ZERO,
            border: Rect::ZERO,
            flex_basis: outer_main,
            inner_flex_basis: outer_main,
            violation: 0.0,
            frozen: false,
            content_flex_fraction: 0.0,
            hypothetical_inner_size: size_with_main(dir, outer_main),
            hypothetical_outer_size: size_with_main(dir, outer_main),
            target_size: Size::ZERO,
            outer_target_size: Size::ZERO,
            baseline: 0.0,
            offset_main: 0.0,
            offset_cross: 0.0,
            oof_candidates: OofCandidates::NONE,
        })
        .collect();
    (constants, available_space, items)
}

/// Run the stock line-collection stage on one public container input.
pub fn solve_container_stock(input: &FlexLinesContainerInput) -> FlexLinesOutput {
    let (constants, available_space, mut items) = stock_parts(input);
    let counts =
        collect_flex_lines(&constants, available_space, &mut items).iter().map(|line| line.items.len()).collect();
    FlexLinesOutput { line_item_counts: counts }
}

fn size_with_main<T: Copy + Default>(dir: FlexDirection, main: T) -> Size<T> {
    if dir.is_row() { Size { width: main, height: T::default() } } else { Size { width: T::default(), height: main } }
}

/// Compute line lengths with the resolved mode using the same accumulation
/// order as the stock stage.
fn line_counts_with_mode(input: &FlexLinesContainerInput, mode: LineBreakMode) -> Vec<usize> {
    record_candidate_call();
    let item_count = input.item_hypothetical_outer_main.len();
    match mode {
        LineBreakMode::SingleLine => vec![item_count],
        LineBreakMode::EachItem => vec![1; item_count],
        LineBreakMode::Definite(limit) => {
            let gap = input.gap_main;
            let sizes = &input.item_hypothetical_outer_main;
            let mut counts = Vec::new();
            let mut start = 0usize;
            while start < item_count {
                let mut line_length = 0.0f32;
                let mut end = item_count;
                let mut index_in_line = 0usize;
                for (offset, &size) in sizes[start..].iter().enumerate() {
                    let gap_contribution = if index_in_line == 0 { 0.0 } else { gap };
                    line_length += size + gap_contribution;
                    if line_length > limit && index_in_line != 0 {
                        end = start + offset;
                        break;
                    }
                    index_in_line += 1;
                }
                counts.push(end - start);
                start = end;
            }
            counts
        }
    }
}

/// Run the candidate solver on one public container input, returning `None`
/// when the input is outside the supported prepared domain.
pub fn solve_container_research(input: &FlexLinesContainerInput) -> Option<FlexLinesOutput> {
    record_candidate_call();
    let mode = line_break_mode(input)?;
    Some(FlexLinesOutput { line_item_counts: line_counts_with_mode(input, mode) })
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_container_dispatch(input: &FlexLinesContainerInput) -> FlexLinesOutput {
    solve_container_research(input).unwrap_or_else(|| solve_container_stock(input))
}

/// Run the stock stage over a batch of containers.
pub fn solve_batch_stock(inputs: &[FlexLinesContainerInput]) -> Vec<FlexLinesOutput> {
    inputs.iter().map(solve_container_stock).collect()
}

/// Run the candidate solver over a batch of containers.
pub fn solve_batch_research(inputs: &[FlexLinesContainerInput]) -> Vec<Option<FlexLinesOutput>> {
    inputs.iter().map(solve_container_research).collect()
}

/// Run the research dispatch path over a batch sequentially.
pub fn solve_batch_dispatch(inputs: &[FlexLinesContainerInput]) -> Vec<FlexLinesOutput> {
    inputs.iter().map(solve_container_dispatch).collect()
}

/// Run the research dispatch path over a batch using up to `threads` CPU
/// threads, parallelising across containers.
pub fn solve_batch_dispatch_parallel(inputs: &[FlexLinesContainerInput], threads: usize) -> Vec<FlexLinesOutput> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1).min(inputs.len());
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<FlexLinesOutput>> = vec![None; inputs.len()];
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

/// Whether the input values make all sums exact in f32, allowing a parallel
/// prefix formulation to match the sequential accumulation exactly.
fn exact_prefix_domain(input: &FlexLinesContainerInput, limit: f32) -> bool {
    let integer = |value: f32| value.is_finite() && value.fract() == 0.0 && value.abs() <= 1_000_000.0;
    if !integer(input.gap_main) || !integer(limit) {
        return false;
    }
    let mut magnitude = input.gap_main.abs() + limit.abs();
    for &size in &input.item_hypothetical_outer_main {
        if !integer(size) {
            return false;
        }
        magnitude += size.abs() + input.gap_main.abs();
    }
    magnitude <= 1_000_000.0
}

/// Within-container CPU parallel formulation: computes the global prefix sums
/// of `(size_i + gap)` in parallel chunks, then scans the prefix array to find
/// line boundaries. Exact only on the integer prefix domain; falls back to the
/// sequential candidate elsewhere. Measured as a dead end (see the subject
/// README) because thread setup exceeds the whole line-collection stage.
pub fn solve_container_research_items_parallel(
    input: &FlexLinesContainerInput,
    threads: usize,
) -> Option<FlexLinesOutput> {
    record_candidate_call();
    let mode = line_break_mode(input)?;
    let item_count = input.item_hypothetical_outer_main.len();
    let threads = threads.max(1).min(item_count);
    let LineBreakMode::Definite(limit) = mode else {
        return Some(FlexLinesOutput { line_item_counts: line_counts_with_mode(input, mode) });
    };
    if threads <= 1 || !exact_prefix_domain(input, limit) {
        return Some(FlexLinesOutput { line_item_counts: line_counts_with_mode(input, mode) });
    }
    let gap = input.gap_main;
    let sizes = &input.item_hypothetical_outer_main;
    let chunk_size = item_count.div_ceil(threads);
    let partials: Vec<(f32, usize, Vec<f32>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = sizes
            .chunks(chunk_size)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                scope.spawn(move || {
                    let mut running = 0.0f32;
                    let mut local = Vec::with_capacity(chunk.len());
                    for (offset, &size) in chunk.iter().enumerate() {
                        let index = chunk_index * chunk_size + offset;
                        let value = if index == 0 { size } else { gap + size };
                        running += value;
                        local.push(running);
                    }
                    (running, chunk.len(), local)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("prefix worker panicked")).collect()
    });
    let mut prefix = Vec::with_capacity(item_count);
    let mut offset = 0.0f32;
    for (sum, len, local) in partials {
        for value in local.into_iter().take(len) {
            prefix.push(offset + value);
        }
        offset += sum;
    }
    let mut counts = Vec::new();
    let mut start = 0usize;
    while start < item_count {
        let mut end = item_count;
        for index in (start + 1)..item_count {
            let before_start = if start == 0 { 0.0 } else { prefix[start - 1] };
            let line_length = prefix[index] - before_start - if start == 0 { 0.0 } else { gap };
            if line_length > limit {
                end = index;
                break;
            }
        }
        counts.push(end - start);
        start = end;
    }
    Some(FlexLinesOutput { line_item_counts: counts })
}

struct PreparedContainer {
    input: FlexLinesContainerInput,
    supported: bool,
    output: FlexLinesOutput,
    mode: Option<LineBreakMode>,
    constants: AlgoConstants,
    available_space: Size<AvailableSpace>,
    stock_items: Vec<FlexItem>,
}

/// Prebuilt batch of flex line-collection containers for measuring solver
/// cores without input conversion or per-call allocations.
pub struct PreparedFlexLinesBatch {
    containers: Vec<PreparedContainer>,
    supported_containers: usize,
    total_items: usize,
}

impl PreparedFlexLinesBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[FlexLinesContainerInput]) -> Self {
        let mut supported_containers = 0usize;
        let mut total_items = 0usize;
        let containers = inputs
            .iter()
            .map(|input| {
                let supported = research_supported(input);
                if supported {
                    supported_containers += 1;
                }
                total_items += input.item_hypothetical_outer_main.len();
                let mode = line_break_mode(input);
                let (constants, available_space, stock_items) = stock_parts(input);
                PreparedContainer {
                    input: input.clone(),
                    supported,
                    output: FlexLinesOutput { line_item_counts: Vec::new() },
                    mode,
                    constants,
                    available_space,
                    stock_items,
                }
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

    /// Reset outputs to empty partitions.
    pub fn reset(&mut self) {
        for container in self.containers.iter_mut() {
            container.output.line_item_counts.clear();
        }
    }

    /// Solve every container with the stock implementation.
    pub fn solve_stock(&mut self) {
        for container in self.containers.iter_mut() {
            let counts =
                collect_flex_lines(&container.constants, container.available_space, &mut container.stock_items)
                    .iter()
                    .map(|line| line.items.len())
                    .collect();
            container.output = FlexLinesOutput { line_item_counts: counts };
        }
    }

    /// Solve every container with the research dispatch path.
    pub fn solve_research(&mut self) {
        for container in self.containers.iter_mut() {
            container.output = if container.supported {
                match container.mode {
                    Some(mode) => FlexLinesOutput { line_item_counts: line_counts_with_mode(&container.input, mode) },
                    None => solve_container_stock(&container.input),
                }
            } else {
                solve_container_stock(&container.input)
            };
        }
    }

    /// Collect the observable outputs of every container.
    pub fn outputs(&self) -> Vec<FlexLinesOutput> {
        self.containers.iter().map(|container| container.output.clone()).collect()
    }
}
