//! Research harness for CSS Grid 1 §11.7 flexible-track expansion (`fr`
//! sizing) with a definite available space. The public input/output types let
//! tests and benchmarks run the stock stage and candidate solvers on identical
//! inputs back to back. Lines outside the supported domain fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::super::types::{GridItem, GridTrack};
use super::expand_flexible_tracks;
use crate::geometry::{AbstractAxis, Size};
use crate::style::{AvailableSpace, MaxTrackSizingFunction, MinTrackSizingFunction, Style};
use crate::tree::{LayoutInput, LayoutOutput, LayoutPartialTree, NodeId, TraversePartialTree};
use crate::util::sys::DefaultCheapStr;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// Largest sum of flex factors accepted by the candidate solver.
const MAX_SUPPORTED_FLEX_SUM: f32 = 1e6;

/// The inputs to flexible-track expansion for one grid axis.
#[derive(Clone, Debug, PartialEq)]
pub struct GridFrAxisInput {
    /// The definite available grid space for this axis.
    pub available_space: f32,
    /// The tracks of this axis, in order.
    pub tracks: Vec<GridFrTrackInput>,
}

/// The input state for one grid track at the flexible-track expansion stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFrTrackInput {
    /// The track's current base size.
    pub base_size: f32,
    /// The track's flex factor if its max track sizing function is `fr`,
    /// otherwise `None`.
    pub flex_factor: Option<f32>,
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
    /// Whether the current thread records grid axes passed to the stage.
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Axes recorded on the current thread while capture is active.
    static CAPTURED_AXES: RefCell<Vec<GridFrAxisInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording definite-axis inputs passed to `expand_flexible_tracks` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().clear());
}

/// Stop recording and return the axes captured since [`start_capture`].
pub fn stop_capture() -> Vec<GridFrAxisInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().drain(..).collect())
}

/// Record a definite axis if capture is active on this thread.
pub(super) fn capture_axis(tracks: &[GridTrack], available_space: f32) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    CAPTURED_AXES.with(|axes| axes.borrow_mut().push(input_from_tracks(tracks, available_space)));
}

fn input_from_tracks(tracks: &[GridTrack], available_space: f32) -> GridFrAxisInput {
    GridFrAxisInput {
        available_space,
        tracks: tracks
            .iter()
            .map(|track| GridFrTrackInput {
                base_size: track.base_size,
                flex_factor: track.is_flexible().then(|| track.flex_factor()),
            })
            .collect(),
    }
}

fn tracks_from_input(input: &GridFrAxisInput) -> Vec<GridTrack> {
    input
        .tracks
        .iter()
        .map(|track| {
            let min = MinTrackSizingFunction::length(0.0);
            let max = match track.flex_factor {
                Some(factor) => MaxTrackSizingFunction::fr(factor),
                None => MaxTrackSizingFunction::length(0.0),
            };
            let mut grid_track = GridTrack::new(min, max);
            grid_track.base_size = track.base_size;
            grid_track
        })
        .collect()
}

fn tracks_supported(tracks: &[GridTrack], available_space: f32) -> bool {
    if !available_space.is_finite() || tracks.is_empty() {
        return false;
    }
    let mut base_sum = 0.0f32;
    let mut flex_sum = 0.0f32;
    for track in tracks {
        if !track.base_size.is_finite() || track.base_size < 0.0 {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
        if track.is_flexible() {
            let factor = track.flex_factor();
            if !factor.is_finite() || factor < 0.0 {
                return false;
            }
            flex_sum += factor;
            if !flex_sum.is_finite() || flex_sum > MAX_SUPPORTED_FLEX_SUM {
                return false;
            }
        }
    }
    true
}

fn input_supported(input: &GridFrAxisInput) -> bool {
    if !input.available_space.is_finite() || input.tracks.is_empty() {
        return false;
    }
    let mut base_sum = 0.0f32;
    let mut flex_sum = 0.0f32;
    for track in &input.tracks {
        if !track.base_size.is_finite() || track.base_size < 0.0 {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
        if let Some(factor) = track.flex_factor {
            if !factor.is_finite() || factor < 0.0 {
                return false;
            }
            flex_sum += factor;
            if !flex_sum.is_finite() || flex_sum > MAX_SUPPORTED_FLEX_SUM {
                return false;
            }
        }
    }
    true
}

/// A flexible track's threshold event for the descending `b / f` sweep.
#[derive(Clone, Copy)]
struct FrEvent {
    threshold: f32,
    base: f32,
    factor: f32,
}

const STACK_EVENT_CAPACITY: usize = 128;

/// Reusable event scratch storage.
struct FrSweepScratch {
    stack_events: [FrEvent; STACK_EVENT_CAPACITY],
    heap_events: Vec<FrEvent>,
}

impl FrSweepScratch {
    const fn new() -> Self {
        Self {
            stack_events: [FrEvent { threshold: 0.0, base: 0.0, factor: 0.0 }; STACK_EVENT_CAPACITY],
            heap_events: Vec::new(),
        }
    }
}

fn solve_tracks_research_with_scratch(
    tracks: &mut [GridTrack],
    available_space: f32,
    scratch: &mut FrSweepScratch,
) -> bool {
    record_candidate_call();
    if !tracks_supported(tracks, available_space) {
        return false;
    }

    let used_all: f32 = tracks.iter().map(|track| track.base_size).sum();
    if available_space - used_all <= 0.0 {
        return true;
    }

    let event_capacity = tracks.len();
    let (events, len) = if event_capacity <= STACK_EVENT_CAPACITY {
        (&mut scratch.stack_events[..], 0usize)
    } else {
        if scratch.heap_events.len() < event_capacity {
            scratch.heap_events.resize(event_capacity, FrEvent { threshold: 0.0, base: 0.0, factor: 0.0 });
        }
        (&mut scratch.heap_events[..], 0usize)
    };
    let mut len = len;
    let mut used = 0.0f32;
    let mut flex_sum = 0.0f32;
    for track in tracks.iter() {
        if track.is_flexible() {
            let factor = track.flex_factor();
            if factor > 0.0 {
                flex_sum += factor;
                events[len] = FrEvent { threshold: track.base_size / factor, base: track.base_size, factor };
                len += 1;
            } else {
                used += track.base_size;
            }
        } else {
            used += track.base_size;
        }
    }

    events[..len].sort_unstable_by(|left, right| {
        right.threshold.partial_cmp(&left.threshold).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut fr = (available_space - used) / f32_max(flex_sum, 1.0);
    for event in events[..len].iter() {
        if event.threshold > fr {
            used += event.base;
            flex_sum -= event.factor;
            fr = (available_space - used) / f32_max(flex_sum, 1.0);
        } else {
            break;
        }
    }

    for track in tracks.iter_mut() {
        if track.is_flexible() {
            let factor = track.flex_factor();
            track.base_size = f32_max(track.base_size, factor * fr);
        }
    }
    true
}

fn f32_max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Minimal tree needed by the stock definite-space branch of
/// `expand_flexible_tracks`; the definite branch never calls tree methods.
struct StockGridTree;

impl TraversePartialTree for StockGridTree {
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
        unreachable!("stock grid research tree has no children")
    }
}

impl LayoutPartialTree for StockGridTree {
    type CoreContainerStyle<'a>
        = &'a Style
    where
        Self: 'a;
    type CustomIdent = DefaultCheapStr;

    fn get_core_container_style(&self, _node_id: NodeId) -> Self::CoreContainerStyle<'_> {
        unreachable!("stock grid definite expansion does not read styles")
    }

    fn set_unrounded_layout(&mut self, _node_id: NodeId, _layout: &crate::tree::Layout) {}

    fn compute_child_layout(&mut self, _node_id: NodeId, _inputs: LayoutInput) -> LayoutOutput {
        unreachable!("stock grid definite expansion does not measure children")
    }
}

/// Run Taffy's stock definite-space `expand_flexible_tracks` on one axis.
fn expand_flexible_tracks_stock(tracks: &mut [GridTrack], available_space: f32) {
    let mut tree = StockGridTree;
    let mut items: [GridItem; 0] = [];
    let other_axis_tracks: [GridTrack; 0] = [];
    expand_flexible_tracks(
        &mut tree,
        AbstractAxis::Inline,
        tracks,
        &other_axis_tracks,
        &mut items,
        None,
        None,
        AvailableSpace::Definite(available_space),
        Size::NONE,
        |_, _, _| None,
    );
}

/// Apply the candidate solver to an internal definite-space track slice.
pub(super) fn try_expand_flexible_tracks(tracks: &mut [GridTrack], available_space: f32) -> bool {
    let mut scratch = FrSweepScratch::new();
    solve_tracks_research_with_scratch(tracks, available_space, &mut scratch)
}

/// Capture an axis and try the candidate at the Taffy seam.
pub(super) fn try_expand_flexible_tracks_with_capture(
    tracks: &mut [GridTrack],
    available_space: AvailableSpace,
) -> bool {
    let AvailableSpace::Definite(available_space) = available_space else {
        return false;
    };
    capture_axis(tracks, available_space);
    try_expand_flexible_tracks(tracks, available_space)
}

/// Run the stock flexible-track stage on one public input.
pub fn solve_axis_stock(input: &GridFrAxisInput) -> Vec<f32> {
    let mut tracks = tracks_from_input(input);
    expand_flexible_tracks_stock(&mut tracks, input.available_space);
    tracks.iter().map(|track| track.base_size).collect()
}

/// Run the candidate solver on one public input, returning `None` when unsupported.
pub fn solve_axis_research(input: &GridFrAxisInput) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let mut tracks = tracks_from_input(input);
    let mut scratch = FrSweepScratch::new();
    if solve_tracks_research_with_scratch(&mut tracks, input.available_space, &mut scratch) {
        Some(tracks.iter().map(|track| track.base_size).collect())
    } else {
        None
    }
}

/// Run the candidate with CPU parallelism inside one axis: track event
/// collection and final updates are chunked across threads, while sorting and
/// the threshold sweep stay serial.
pub fn solve_axis_research_within_unit_parallel(input: &GridFrAxisInput, threads: usize) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    if input.tracks.is_empty() {
        return Some(Vec::new());
    }
    let threads = threads.max(1).min(input.tracks.len());
    let chunk_size = input.tracks.len().div_ceil(threads);

    let partials: Vec<(f32, f32, f32, Vec<FrEvent>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut base_sum = 0.0f32;
                    let mut used = 0.0f32;
                    let mut flex_sum = 0.0f32;
                    let mut events = Vec::new();
                    for track in chunk {
                        base_sum += track.base_size;
                        if let Some(factor) = track.flex_factor {
                            if factor > 0.0 {
                                flex_sum += factor;
                                events.push(FrEvent {
                                    threshold: track.base_size / factor,
                                    base: track.base_size,
                                    factor,
                                });
                            } else {
                                used += track.base_size;
                            }
                        } else {
                            used += track.base_size;
                        }
                    }
                    (base_sum, used, flex_sum, events)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-axis worker panicked")).collect()
    });

    let mut base_sum = 0.0f32;
    let mut used = 0.0f32;
    let mut flex_sum = 0.0f32;
    let mut events = Vec::new();
    for (chunk_base_sum, chunk_used, chunk_flex_sum, mut chunk_events) in partials {
        base_sum += chunk_base_sum;
        used += chunk_used;
        flex_sum += chunk_flex_sum;
        events.append(&mut chunk_events);
    }
    if input.available_space - base_sum <= 0.0 {
        return Some(input.tracks.iter().map(|track| track.base_size).collect());
    }
    events.sort_unstable_by(|left, right| {
        right.threshold.partial_cmp(&left.threshold).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut fr = (input.available_space - used) / f32_max(flex_sum, 1.0);
    for event in events.iter() {
        if event.threshold > fr {
            used += event.base;
            flex_sum -= event.factor;
            fr = (input.available_space - used) / f32_max(flex_sum, 1.0);
        } else {
            break;
        }
    }

    let chunk_outputs: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|track| match track.flex_factor {
                            Some(factor) => f32_max(track.base_size, factor * fr),
                            None => track.base_size,
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-axis output worker panicked")).collect()
    });
    Some(chunk_outputs.into_iter().flatten().collect())
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_axis_dispatch(input: &GridFrAxisInput) -> Vec<f32> {
    if let Some(output) = solve_axis_research(input) { output } else { solve_axis_stock(input) }
}

/// Whether the candidate supports this axis input.
pub fn research_supported(input: &GridFrAxisInput) -> bool {
    input_supported(input)
}

/// Run the stock stage over a batch of axes.
pub fn solve_batch_stock(inputs: &[GridFrAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_stock).collect()
}

/// Run the candidate solver over a batch of axes.
pub fn solve_batch_research(inputs: &[GridFrAxisInput]) -> Vec<Option<Vec<f32>>> {
    inputs.iter().map(solve_axis_research).collect()
}

/// Run the research dispatch path over a batch of axes sequentially.
pub fn solve_batch_dispatch(inputs: &[GridFrAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_dispatch).collect()
}

/// Run the research dispatch path over a batch of axes using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[GridFrAxisInput], threads: usize) -> Vec<Vec<f32>> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let threads = threads.max(1);
    let chunk_size = inputs.len().div_ceil(threads);
    let mut results: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
    std::thread::scope(|scope| {
        for (input_chunk, output_chunk) in inputs.chunks(chunk_size).zip(results.chunks_mut(chunk_size)) {
            scope.spawn(move || {
                for (input, slot) in input_chunk.iter().zip(output_chunk.iter_mut()) {
                    *slot = Some(solve_axis_dispatch(input));
                }
            });
        }
    });
    results.into_iter().map(|result| result.expect("parallel solve fills every result slot")).collect()
}

struct PreparedAxis {
    tracks: Vec<GridTrack>,
    initial_bases: Vec<f32>,
    available_space: f32,
    supported: bool,
}

/// Prebuilt batch of grid axes for measuring solver cores without input
/// conversion or per-call allocations.
pub struct PreparedGridBatch {
    axes: Vec<PreparedAxis>,
    scratch: FrSweepScratch,
    supported_count: usize,
}

impl PreparedGridBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[GridFrAxisInput]) -> Self {
        let mut supported_count = 0usize;
        let axes = inputs
            .iter()
            .map(|input| {
                let tracks = tracks_from_input(input);
                let supported = tracks_supported(&tracks, input.available_space);
                if supported {
                    supported_count += 1;
                }
                let initial_bases = tracks.iter().map(|track| track.base_size).collect();
                PreparedAxis { tracks, initial_bases, available_space: input.available_space, supported }
            })
            .collect();
        Self { axes, scratch: FrSweepScratch::new(), supported_count }
    }

    /// Number of prepared axes.
    pub fn len(&self) -> usize {
        self.axes.len()
    }

    /// Whether the batch contains no axes.
    pub fn is_empty(&self) -> bool {
        self.axes.is_empty()
    }

    /// Number of axes supported by the candidate.
    pub fn supported_count(&self) -> usize {
        self.supported_count
    }

    /// Reset every track's base size to its initial value.
    pub fn reset(&mut self) {
        for axis in self.axes.iter_mut() {
            for (track, base) in axis.tracks.iter_mut().zip(axis.initial_bases.iter()) {
                track.base_size = *base;
            }
        }
    }

    /// Solve every axis with the stock implementation.
    pub fn solve_stock(&mut self) {
        for axis in self.axes.iter_mut() {
            expand_flexible_tracks_stock(&mut axis.tracks, axis.available_space);
        }
    }

    /// Solve every axis with the research dispatch path.
    pub fn solve_research(&mut self) {
        let PreparedGridBatch { axes, scratch, .. } = self;
        for axis in axes.iter_mut() {
            if !axis.supported || !solve_tracks_research_with_scratch(&mut axis.tracks, axis.available_space, scratch) {
                expand_flexible_tracks_stock(&mut axis.tracks, axis.available_space);
            }
        }
    }

    /// Collect the observable base sizes of every axis.
    pub fn outputs(&self) -> Vec<Vec<f32>> {
        self.axes.iter().map(|axis| axis.tracks.iter().map(|track| track.base_size).collect()).collect()
    }
}
