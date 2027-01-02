//! Research harness for CSS Grid 1 §11.6 *Maximize Tracks* with a definite
//! available grid space. The public input/output types let tests and
//! benchmarks run the stock stage and candidate solvers on identical inputs
//! back to back. Axes outside the supported domain fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::super::types::GridTrack;
use super::maximise_tracks;
use crate::style::AvailableSpace;
use crate::util::sys::f32_min;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// Small constant matching the stock distribution threshold.
const THRESHOLD: f32 = 0.01;

/// The inputs to track maximisation for one grid axis.
#[derive(Clone, Debug, PartialEq)]
pub struct GridMaximiseAxisInput {
    /// The available grid space for this axis.
    pub available_space: AvailableSpace,
    /// The tracks of this axis, in order.
    pub tracks: Vec<GridMaximiseTrackInput>,
}

/// The input state for one grid track at the maximisation stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridMaximiseTrackInput {
    /// The track's current base size.
    pub base_size: f32,
    /// The track's growth limit.
    pub growth_limit: f32,
    /// The track's resolved `fit-content()` limit (`f32::INFINITY` if none).
    pub fit_content_limit: f32,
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
    static CAPTURED_AXES: RefCell<Vec<GridMaximiseAxisInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording axis inputs passed to `maximise_tracks` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().clear());
}

/// Stop recording and return the axes captured since [`start_capture`].
pub fn stop_capture() -> Vec<GridMaximiseAxisInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().drain(..).collect())
}

/// Record an axis input if capture is active on this thread.
pub(super) fn capture_axis(tracks: &[GridTrack], available_space: AvailableSpace) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    CAPTURED_AXES.with(|axes| axes.borrow_mut().push(input_from_tracks(tracks, available_space)));
}

fn input_from_tracks(tracks: &[GridTrack], available_space: AvailableSpace) -> GridMaximiseAxisInput {
    GridMaximiseAxisInput {
        available_space,
        tracks: tracks
            .iter()
            .map(|track| GridMaximiseTrackInput {
                base_size: track.base_size,
                growth_limit: track.growth_limit,
                fit_content_limit: track.fit_content_limit,
            })
            .collect(),
    }
}

fn tracks_from_input(input: &GridMaximiseAxisInput) -> Vec<GridTrack> {
    let min = crate::style::MinTrackSizingFunction::length(0.0);
    let max = crate::style::MaxTrackSizingFunction::length(0.0);
    input
        .tracks
        .iter()
        .map(|track| {
            let mut grid_track = GridTrack::new(min, max);
            grid_track.base_size = track.base_size;
            grid_track.growth_limit = track.growth_limit;
            grid_track.fit_content_limit = track.fit_content_limit;
            grid_track
        })
        .collect()
}

fn track_supported(track: &GridMaximiseTrackInput) -> bool {
    track.base_size.is_finite()
        && track.base_size >= 0.0
        && track.growth_limit.is_finite()
        && track.growth_limit >= 0.0
        && track.fit_content_limit >= 0.0
        && (track.fit_content_limit.is_finite() || track.fit_content_limit == f32::INFINITY)
}

fn input_supported(input: &GridMaximiseAxisInput) -> bool {
    let AvailableSpace::Definite(available_space) = input.available_space else {
        return false;
    };
    if !available_space.is_finite() || input.tracks.is_empty() {
        return false;
    }
    let mut base_sum = 0.0f32;
    for track in &input.tracks {
        if !track_supported(track) {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
    }
    true
}

fn tracks_supported(tracks: &[GridTrack], available_space: f32) -> bool {
    if !available_space.is_finite() || tracks.is_empty() {
        return false;
    }
    let mut base_sum = 0.0f32;
    for track in tracks {
        if track.item_incurred_increase != 0.0
            || !track.base_size.is_finite()
            || track.base_size < 0.0
            || !track.growth_limit.is_finite()
            || track.growth_limit < 0.0
            || track.fit_content_limit < 0.0
            || !(track.fit_content_limit.is_finite() || track.fit_content_limit == f32::INFINITY)
        {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
    }
    true
}

/// A track's capacity for growth at the maximisation stage.
#[derive(Clone, Copy)]
struct CapacityEvent {
    capacity: f32,
    index: u32,
}

const STACK_EVENT_CAPACITY: usize = 128;

/// Reusable capacity-event scratch storage.
struct MaximiseScratch {
    stack_events: [CapacityEvent; STACK_EVENT_CAPACITY],
    heap_events: Vec<CapacityEvent>,
}

impl MaximiseScratch {
    const fn new() -> Self {
        Self {
            stack_events: [CapacityEvent { capacity: 0.0, index: 0 }; STACK_EVENT_CAPACITY],
            heap_events: Vec::new(),
        }
    }
}

#[inline(always)]
fn capacity_of(base_size: f32, growth_limit: f32, fit_content_limit: f32) -> f32 {
    f32_min(growth_limit, fit_content_limit) - base_size
}

/// Whether a track frozen by the sweep lands just below its limit in `f32`,
/// where the stock iterative loop can stall on its remaining ulp budget.
fn sweep_has_rounding_stall(
    base_size: f32,
    growth_limit: f32,
    fit_content_limit: f32,
    capacity: f32,
    level: f32,
) -> bool {
    let limit = f32_min(growth_limit, fit_content_limit);
    capacity > 0.0 && capacity <= level && base_size + capacity < limit
}

fn sweep_level(events: &mut [CapacityEvent], mut remaining: f32) -> f32 {
    events.sort_unstable_by(|left, right| {
        left.capacity
            .partial_cmp(&right.capacity)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.index.cmp(&right.index))
    });
    let mut level = 0.0f32;
    let mut active = events.len();
    for event in events.iter() {
        if active == 0 {
            break;
        }
        let extra = event.capacity - level;
        if extra <= 0.0 {
            active -= 1;
            continue;
        }
        let cost = extra * active as f32;
        if cost <= remaining {
            level = event.capacity;
            remaining -= cost;
            active -= 1;
        } else {
            level += remaining / active as f32;
            break;
        }
    }
    level
}

fn solve_input_research(input: &GridMaximiseAxisInput) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let AvailableSpace::Definite(available_space) = input.available_space else {
        return None;
    };
    let used_space: f32 = input.tracks.iter().map(|track| track.base_size).sum();
    let free_space = available_space - used_space;
    if free_space <= THRESHOLD {
        return Some(input.tracks.iter().map(|track| track.base_size).collect());
    }

    let mut scratch = MaximiseScratch::new();
    let event_capacity = input.tracks.len();
    let events = if event_capacity <= STACK_EVENT_CAPACITY {
        &mut scratch.stack_events[..]
    } else {
        if scratch.heap_events.len() < event_capacity {
            scratch.heap_events.resize(event_capacity, CapacityEvent { capacity: 0.0, index: 0 });
        }
        &mut scratch.heap_events[..]
    };
    let mut len = 0usize;
    for (index, track) in input.tracks.iter().enumerate() {
        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
        if capacity > 0.0 {
            events[len] = CapacityEvent { capacity, index: index as u32 };
            len += 1;
        }
    }
    if len == 0 {
        return Some(input.tracks.iter().map(|track| track.base_size).collect());
    }
    let level = sweep_level(&mut events[..len], free_space);
    if input.tracks.iter().any(|track| {
        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
        sweep_has_rounding_stall(track.base_size, track.growth_limit, track.fit_content_limit, capacity, level)
    }) {
        return Some(solve_axis_stock(input));
    }
    Some(
        input
            .tracks
            .iter()
            .map(|track| {
                let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
                if capacity > 0.0 { track.base_size + f32_min(capacity, level) } else { track.base_size }
            })
            .collect(),
    )
}

fn solve_tracks_research_with_scratch(
    tracks: &mut [GridTrack],
    available_space: f32,
    scratch: &mut MaximiseScratch,
) -> bool {
    record_candidate_call();
    if !tracks_supported(tracks, available_space) {
        return false;
    }
    let used_space: f32 = tracks.iter().map(|track| track.base_size).sum();
    let free_space = available_space - used_space;
    if free_space <= THRESHOLD {
        return true;
    }
    let event_capacity = tracks.len();
    let events = if event_capacity <= STACK_EVENT_CAPACITY {
        &mut scratch.stack_events[..]
    } else {
        if scratch.heap_events.len() < event_capacity {
            scratch.heap_events.resize(event_capacity, CapacityEvent { capacity: 0.0, index: 0 });
        }
        &mut scratch.heap_events[..]
    };
    let mut len = 0usize;
    for (index, track) in tracks.iter().enumerate() {
        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
        if capacity > 0.0 {
            events[len] = CapacityEvent { capacity, index: index as u32 };
            len += 1;
        }
    }
    if len == 0 {
        return true;
    }
    let level = sweep_level(&mut events[..len], free_space);
    if tracks.iter().any(|track| {
        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
        sweep_has_rounding_stall(track.base_size, track.growth_limit, track.fit_content_limit, capacity, level)
    }) {
        return false;
    }
    for track in tracks.iter_mut() {
        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
        if capacity > 0.0 {
            track.base_size += f32_min(capacity, level);
        }
    }
    true
}

/// Apply the candidate solver to an internal track slice.
pub(super) fn try_maximise_tracks(tracks: &mut [GridTrack], available_space: AvailableSpace) -> bool {
    let AvailableSpace::Definite(available_space) = available_space else {
        return false;
    };
    let mut scratch = MaximiseScratch::new();
    solve_tracks_research_with_scratch(tracks, available_space, &mut scratch)
}

/// Capture an axis and try the candidate at the Taffy seam.
pub(super) fn try_maximise_tracks_with_capture(tracks: &mut [GridTrack], available_space: AvailableSpace) -> bool {
    capture_axis(tracks, available_space);
    try_maximise_tracks(tracks, available_space)
}

/// Run the stock maximise-tracks stage on one public input.
pub fn solve_axis_stock(input: &GridMaximiseAxisInput) -> Vec<f32> {
    let mut tracks = tracks_from_input(input);
    maximise_tracks(&mut tracks, input.available_space);
    tracks.iter().map(|track| track.base_size).collect()
}

/// Run the candidate solver on one public input, returning `None` when unsupported.
pub fn solve_axis_research(input: &GridMaximiseAxisInput) -> Option<Vec<f32>> {
    solve_input_research(input)
}

/// Run the candidate with CPU parallelism inside one axis: capacity collection
/// and final track updates are chunked across threads, while sorting and the
/// level sweep stay serial.
pub fn solve_axis_research_within_unit_parallel(input: &GridMaximiseAxisInput, threads: usize) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let AvailableSpace::Definite(available_space) = input.available_space else {
        return None;
    };
    if input.tracks.is_empty() {
        return Some(Vec::new());
    }
    let threads = threads.max(1).min(input.tracks.len());
    let chunk_size = input.tracks.len().div_ceil(threads);

    let partials: Vec<(f32, Vec<CapacityEvent>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let chunk_offset = chunk_index * chunk_size;
                scope.spawn(move || {
                    let mut base_sum = 0.0f32;
                    let mut events = Vec::new();
                    for (local_index, track) in chunk.iter().enumerate() {
                        base_sum += track.base_size;
                        let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
                        if capacity > 0.0 {
                            events.push(CapacityEvent { capacity, index: (chunk_offset + local_index) as u32 });
                        }
                    }
                    (base_sum, events)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-axis worker panicked")).collect()
    });

    let mut used_space = 0.0f32;
    let mut events = Vec::new();
    for (chunk_base_sum, mut chunk_events) in partials {
        used_space += chunk_base_sum;
        events.append(&mut chunk_events);
    }
    let free_space = available_space - used_space;
    if free_space <= THRESHOLD {
        return Some(input.tracks.iter().map(|track| track.base_size).collect());
    }
    let level = if events.is_empty() { 0.0 } else { sweep_level(&mut events, free_space) };

    let chunk_outputs: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|track| {
                            let capacity = capacity_of(track.base_size, track.growth_limit, track.fit_content_limit);
                            if capacity > 0.0 { track.base_size + f32_min(capacity, level) } else { track.base_size }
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
pub fn solve_axis_dispatch(input: &GridMaximiseAxisInput) -> Vec<f32> {
    if let Some(output) = solve_axis_research(input) { output } else { solve_axis_stock(input) }
}

/// Whether the candidate supports this axis input.
pub fn research_supported(input: &GridMaximiseAxisInput) -> bool {
    input_supported(input)
}

/// Run the stock stage over a batch of axes.
pub fn solve_batch_stock(inputs: &[GridMaximiseAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_stock).collect()
}

/// Run the candidate solver over a batch of axes.
pub fn solve_batch_research(inputs: &[GridMaximiseAxisInput]) -> Vec<Option<Vec<f32>>> {
    inputs.iter().map(solve_axis_research).collect()
}

/// Run the research dispatch path over a batch of axes sequentially.
pub fn solve_batch_dispatch(inputs: &[GridMaximiseAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_dispatch).collect()
}

/// Run the research dispatch path over a batch of axes using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[GridMaximiseAxisInput], threads: usize) -> Vec<Vec<f32>> {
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
    available_space: AvailableSpace,
    supported: bool,
}

/// Prebuilt batch of grid axes for measuring solver cores without input
/// conversion or per-call allocations.
pub struct PreparedGridMaximiseBatch {
    axes: Vec<PreparedAxis>,
    scratch: MaximiseScratch,
    supported_count: usize,
}

impl PreparedGridMaximiseBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[GridMaximiseAxisInput]) -> Self {
        let mut supported_count = 0usize;
        let axes = inputs
            .iter()
            .map(|input| {
                let tracks = tracks_from_input(input);
                let supported = match input.available_space {
                    AvailableSpace::Definite(available_space) => tracks_supported(&tracks, available_space),
                    _ => false,
                };
                if supported {
                    supported_count += 1;
                }
                let initial_bases = tracks.iter().map(|track| track.base_size).collect();
                PreparedAxis { tracks, initial_bases, available_space: input.available_space, supported }
            })
            .collect();
        Self { axes, scratch: MaximiseScratch::new(), supported_count }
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
                track.item_incurred_increase = 0.0;
            }
        }
    }

    /// Solve every axis with the stock implementation.
    pub fn solve_stock(&mut self) {
        for axis in self.axes.iter_mut() {
            maximise_tracks(&mut axis.tracks, axis.available_space);
        }
    }

    /// Solve every axis with the research dispatch path.
    pub fn solve_research(&mut self) {
        let PreparedGridMaximiseBatch { axes, scratch, .. } = self;
        for axis in axes.iter_mut() {
            let solved = axis.supported
                && match axis.available_space {
                    AvailableSpace::Definite(available_space) => {
                        solve_tracks_research_with_scratch(&mut axis.tracks, available_space, scratch)
                    }
                    _ => false,
                };
            if !solved {
                maximise_tracks(&mut axis.tracks, axis.available_space);
            }
        }
    }

    /// Collect the observable base sizes of every axis.
    pub fn outputs(&self) -> Vec<Vec<f32>> {
        self.axes.iter().map(|axis| axis.tracks.iter().map(|track| track.base_size).collect()).collect()
    }
}
