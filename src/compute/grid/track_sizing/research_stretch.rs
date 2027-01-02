//! Research harness for CSS Grid 1 §11.8 *Stretch auto Tracks* with a
//! definite available grid space (or a definite min size when the available
//! space is indefinite). The public input/output types let tests and
//! benchmarks run the stock stage and candidate solvers on identical inputs
//! back to back. Axes outside the supported domain fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::super::types::GridTrack;
use super::stretch_auto_tracks;
use crate::style::{AvailableSpace, MaxTrackSizingFunction, MinTrackSizingFunction};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// The inputs to auto-track stretching for one grid axis.
#[derive(Clone, Debug, PartialEq)]
pub struct GridStretchAxisInput {
    /// The available grid space used for expansion.
    pub available_space: AvailableSpace,
    /// The container's inner min size in this axis, if definite.
    pub min_size: Option<f32>,
    /// The tracks of this axis, in order.
    pub tracks: Vec<GridStretchTrackInput>,
}

/// The input state for one grid track at the auto-stretch stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridStretchTrackInput {
    /// The track's current base size.
    pub base_size: f32,
    /// Whether the track has an `auto` max track sizing function.
    pub is_auto: bool,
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
    static CAPTURED_AXES: RefCell<Vec<GridStretchAxisInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording axis inputs passed to `stretch_auto_tracks` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().clear());
}

/// Stop recording and return the axes captured since [`start_capture`].
pub fn stop_capture() -> Vec<GridStretchAxisInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().drain(..).collect())
}

/// Record an axis input if capture is active on this thread.
pub(super) fn capture_axis(tracks: &[GridTrack], min_size: Option<f32>, available_space: AvailableSpace) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    CAPTURED_AXES.with(|axes| {
        axes.borrow_mut().push(GridStretchAxisInput {
            available_space,
            min_size,
            tracks: tracks
                .iter()
                .map(|track| GridStretchTrackInput {
                    base_size: track.base_size,
                    is_auto: track.max_track_sizing_function.is_auto(),
                })
                .collect(),
        })
    });
}

fn tracks_from_input(input: &GridStretchAxisInput) -> Vec<GridTrack> {
    let min = MinTrackSizingFunction::length(0.0);
    input
        .tracks
        .iter()
        .map(|track| {
            let max = if track.is_auto { MaxTrackSizingFunction::auto() } else { MaxTrackSizingFunction::length(0.0) };
            let mut grid_track = GridTrack::new(min, max);
            grid_track.base_size = track.base_size;
            grid_track
        })
        .collect()
}

fn target_space(available_space: AvailableSpace, min_size: Option<f32>) -> Option<f32> {
    match available_space {
        AvailableSpace::Definite(value) if value.is_finite() => Some(value),
        AvailableSpace::MinContent | AvailableSpace::MaxContent => min_size.filter(|value| value.is_finite()),
        _ => None,
    }
}

fn input_supported(input: &GridStretchAxisInput) -> bool {
    if input.tracks.is_empty() {
        return false;
    }
    if input.min_size.is_some_and(|value| !value.is_finite()) {
        return false;
    }
    if target_space(input.available_space, input.min_size).is_none() {
        return false;
    }
    let mut base_sum = 0.0f32;
    for track in &input.tracks {
        if !track.base_size.is_finite() || track.base_size < 0.0 {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
    }
    true
}

fn tracks_supported(tracks: &[GridTrack], available_space: AvailableSpace, min_size: Option<f32>) -> bool {
    if tracks.is_empty() || min_size.is_some_and(|value| !value.is_finite()) {
        return false;
    }
    if target_space(available_space, min_size).is_none() {
        return false;
    }
    let mut base_sum = 0.0f32;
    for track in tracks {
        if !track.base_size.is_finite() || track.base_size < 0.0 {
            return false;
        }
        base_sum += track.base_size;
        if !base_sum.is_finite() {
            return false;
        }
    }
    true
}

fn solve_tracks_research(tracks: &mut [GridTrack], available_space: AvailableSpace, min_size: Option<f32>) -> bool {
    record_candidate_call();
    if !tracks_supported(tracks, available_space, min_size) {
        return false;
    }
    let Some(target) = target_space(available_space, min_size) else {
        return false;
    };
    let mut auto_count = 0usize;
    let mut used_space = 0.0f32;
    for track in tracks.iter() {
        used_space += track.base_size;
        if track.max_track_sizing_function.is_auto() {
            auto_count += 1;
        }
    }
    if auto_count == 0 {
        return true;
    }
    let free_space = target - used_space;
    if free_space <= 0.0 {
        return true;
    }
    let extra_space_per_auto_track = free_space / auto_count as f32;
    for track in tracks.iter_mut() {
        if track.max_track_sizing_function.is_auto() {
            track.base_size += extra_space_per_auto_track;
        }
    }
    true
}

/// Apply the candidate solver to an internal track slice.
pub(super) fn try_stretch_auto_tracks(
    tracks: &mut [GridTrack],
    min_size: Option<f32>,
    available_space: AvailableSpace,
) -> bool {
    solve_tracks_research(tracks, available_space, min_size)
}

/// Capture an axis and try the candidate at the Taffy seam.
pub(super) fn try_stretch_auto_tracks_with_capture(
    tracks: &mut [GridTrack],
    min_size: Option<f32>,
    available_space: AvailableSpace,
) -> bool {
    capture_axis(tracks, min_size, available_space);
    try_stretch_auto_tracks(tracks, min_size, available_space)
}

/// Run the stock stretch-auto-tracks stage on one public input.
pub fn solve_axis_stock(input: &GridStretchAxisInput) -> Vec<f32> {
    let mut tracks = tracks_from_input(input);
    stretch_auto_tracks(&mut tracks, input.min_size, input.available_space);
    tracks.iter().map(|track| track.base_size).collect()
}

/// Run the candidate solver on one public input, returning `None` when unsupported.
pub fn solve_axis_research(input: &GridStretchAxisInput) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let target = target_space(input.available_space, input.min_size)?;
    let mut auto_count = 0usize;
    let mut used_space = 0.0f32;
    for track in input.tracks.iter() {
        used_space += track.base_size;
        if track.is_auto {
            auto_count += 1;
        }
    }
    let extra =
        if auto_count > 0 && target - used_space > 0.0 { (target - used_space) / auto_count as f32 } else { 0.0 };
    Some(
        input
            .tracks
            .iter()
            .map(|track| if track.is_auto { track.base_size + extra } else { track.base_size })
            .collect(),
    )
}

/// Run the candidate with CPU parallelism inside one axis: auto count and base
/// sum collection and final track updates are chunked across threads.
pub fn solve_axis_research_within_unit_parallel(input: &GridStretchAxisInput, threads: usize) -> Option<Vec<f32>> {
    record_candidate_call();
    if !input_supported(input) {
        return None;
    }
    let target = target_space(input.available_space, input.min_size)?;
    let threads = threads.max(1).min(input.tracks.len());
    let chunk_size = input.tracks.len().div_ceil(threads);

    let partials: Vec<(usize, f32)> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut auto_count = 0usize;
                    let mut base_sum = 0.0f32;
                    for track in chunk {
                        base_sum += track.base_size;
                        if track.is_auto {
                            auto_count += 1;
                        }
                    }
                    (auto_count, base_sum)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-axis worker panicked")).collect()
    });

    let mut auto_count = 0usize;
    let mut used_space = 0.0f32;
    for (chunk_auto_count, chunk_base_sum) in partials {
        auto_count += chunk_auto_count;
        used_space += chunk_base_sum;
    }
    let extra =
        if auto_count > 0 && target - used_space > 0.0 { (target - used_space) / auto_count as f32 } else { 0.0 };

    let chunk_outputs: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = input
            .tracks
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|track| if track.is_auto { track.base_size + extra } else { track.base_size })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("within-axis output worker panicked")).collect()
    });
    Some(chunk_outputs.into_iter().flatten().collect())
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_axis_dispatch(input: &GridStretchAxisInput) -> Vec<f32> {
    if let Some(output) = solve_axis_research(input) { output } else { solve_axis_stock(input) }
}

/// Whether the candidate supports this axis input.
pub fn research_supported(input: &GridStretchAxisInput) -> bool {
    input_supported(input)
}

/// Run the stock stage over a batch of axes.
pub fn solve_batch_stock(inputs: &[GridStretchAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_stock).collect()
}

/// Run the candidate solver over a batch of axes.
pub fn solve_batch_research(inputs: &[GridStretchAxisInput]) -> Vec<Option<Vec<f32>>> {
    inputs.iter().map(solve_axis_research).collect()
}

/// Run the research dispatch path over a batch of axes sequentially.
pub fn solve_batch_dispatch(inputs: &[GridStretchAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_dispatch).collect()
}

/// Run the research dispatch path over a batch of axes using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[GridStretchAxisInput], threads: usize) -> Vec<Vec<f32>> {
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
    min_size: Option<f32>,
    supported: bool,
}

/// Prebuilt batch of grid axes for measuring solver cores without input
/// conversion or per-call allocations.
pub struct PreparedGridStretchBatch {
    axes: Vec<PreparedAxis>,
    supported_count: usize,
}

impl PreparedGridStretchBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[GridStretchAxisInput]) -> Self {
        let mut supported_count = 0usize;
        let axes = inputs
            .iter()
            .map(|input| {
                let tracks = tracks_from_input(input);
                let supported = tracks_supported(&tracks, input.available_space, input.min_size);
                if supported {
                    supported_count += 1;
                }
                let initial_bases = tracks.iter().map(|track| track.base_size).collect();
                PreparedAxis {
                    tracks,
                    initial_bases,
                    available_space: input.available_space,
                    min_size: input.min_size,
                    supported,
                }
            })
            .collect();
        Self { axes, supported_count }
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
            stretch_auto_tracks(&mut axis.tracks, axis.min_size, axis.available_space);
        }
    }

    /// Solve every axis with the research dispatch path.
    pub fn solve_research(&mut self) {
        for axis in self.axes.iter_mut() {
            let solved = axis.supported && solve_tracks_research(&mut axis.tracks, axis.available_space, axis.min_size);
            if !solved {
                stretch_auto_tracks(&mut axis.tracks, axis.min_size, axis.available_space);
            }
        }
    }

    /// Collect the observable base sizes of every axis.
    pub fn outputs(&self) -> Vec<Vec<f32>> {
        self.axes.iter().map(|axis| axis.tracks.iter().map(|track| track.base_size).collect()).collect()
    }
}
