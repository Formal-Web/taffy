//! Research harness for CSS Grid §12.8 track alignment (`align_tracks`) on
//! finite track lists. The candidate precomputes the first/rest alignment
//! offsets once per axis and then performs a single offset/prefix pass; other
//! inputs fall back to stock.
#![allow(clippy::missing_docs_in_private_items)]

use super::super::types::GridTrack;
use super::align_tracks;
use crate::compute::common::alignment::{apply_alignment_fallback, compute_alignment_offset};
use crate::geometry::Line;
use crate::style::{AlignContent, AlignContentKeyword};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

/// The inputs to track alignment for one grid axis.
#[derive(Clone, Debug, PartialEq)]
pub struct GridAlignAxisInput {
    /// The grid container's content-box size in this axis.
    pub content_box_size: f32,
    /// Padding start/end in this axis.
    pub padding: Line<f32>,
    /// Border start/end in this axis.
    pub border: Line<f32>,
    /// The aligned track slice (`gutter, track, gutter, ...`, even indices are gutters).
    pub tracks: Vec<GridAlignTrackInput>,
    /// The track alignment style (`align-content` / `justify-content`).
    pub alignment: AlignContent,
    /// Whether the axis is reversed (RTL inline axis).
    pub axis_is_reversed: bool,
}

/// The input state for one track at the alignment stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridAlignTrackInput {
    /// The track's base size.
    pub base_size: f32,
    /// Whether the track is collapsed.
    pub is_collapsed: bool,
}

/// Precomputed axis-level alignment scalars used by CPU/GPU kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridAlignScalars {
    pub(crate) start_offset: f32,
    pub(crate) first_offset: f32,
    pub(crate) spacing: f32,
    pub(crate) reversed: bool,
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
    static CAPTURED_AXES: RefCell<Vec<GridAlignAxisInput>> = const { RefCell::new(Vec::new()) };
}

/// Start recording axis inputs passed to `align_tracks` on this thread.
pub fn start_capture() {
    CAPTURE_ACTIVE.with(|active| active.set(true));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().clear());
}

/// Stop recording and return the axes captured since [`start_capture`].
pub fn stop_capture() -> Vec<GridAlignAxisInput> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_AXES.with(|axes| axes.borrow_mut().drain(..).collect())
}

pub(super) fn capture_axis(
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    tracks: &[GridTrack],
    alignment: AlignContent,
    axis_is_reversed: bool,
) {
    if !CAPTURE_ACTIVE.with(|active| active.get()) {
        return;
    }
    CAPTURED_AXES.with(|axes| {
        axes.borrow_mut().push(GridAlignAxisInput {
            content_box_size,
            padding,
            border,
            tracks: tracks
                .iter()
                .map(|track| GridAlignTrackInput { base_size: track.base_size, is_collapsed: track.is_collapsed })
                .collect(),
            alignment,
            axis_is_reversed,
        })
    });
}

fn tracks_from_input(input: &GridAlignAxisInput) -> Vec<GridTrack> {
    input
        .tracks
        .iter()
        .map(|track| {
            let mut grid_track = GridTrack::gutter(crate::style::LengthPercentage::length(track.base_size));
            grid_track.base_size = track.base_size;
            grid_track.is_collapsed = track.is_collapsed;
            grid_track
        })
        .collect()
}

fn finite_line(line: Line<f32>) -> bool {
    line.start.is_finite() && line.end.is_finite()
}

fn input_supported(input: &GridAlignAxisInput) -> bool {
    if input.tracks.is_empty()
        || input.alignment.keyword == AlignContentKeyword::Normal
        || !input.content_box_size.is_finite()
        || !finite_line(input.padding)
        || !finite_line(input.border)
    {
        return false;
    }
    let mut used = 0.0f32;
    for track in &input.tracks {
        if !track.base_size.is_finite() {
            return false;
        }
        used += track.base_size;
        if !used.is_finite() {
            return false;
        }
    }
    true
}

fn tracks_supported(
    tracks: &[GridTrack],
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    alignment: AlignContent,
) -> bool {
    if tracks.is_empty()
        || alignment.keyword == AlignContentKeyword::Normal
        || !content_box_size.is_finite()
        || !finite_line(padding)
        || !finite_line(border)
    {
        return false;
    }
    let mut used = 0.0f32;
    for track in tracks {
        if !track.base_size.is_finite() {
            return false;
        }
        used += track.base_size;
        if !used.is_finite() {
            return false;
        }
    }
    true
}

fn compute_scalars(
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    base_sizes: impl Iterator<Item = (f32, bool)>,
    alignment: AlignContent,
    axis_is_reversed: bool,
) -> GridAlignScalars {
    let mut used_size = 0.0f32;
    let mut num_tracks = 0usize;
    for (index, (base_size, is_collapsed)) in base_sizes.enumerate() {
        used_size += base_size;
        if index % 2 == 1 && !is_collapsed {
            num_tracks += 1;
        }
    }
    let free_space = content_box_size - used_size;
    let origin = padding.start + border.start;
    let track_alignment = apply_alignment_fallback(free_space, num_tracks, alignment);
    let track_alignment = if axis_is_reversed { track_alignment.reversed() } else { track_alignment };
    let empty_grid_offset = if num_tracks == 0 {
        compute_alignment_offset(free_space, num_tracks, 0.0, track_alignment, false, true)
    } else {
        0.0
    };
    let first_offset = compute_alignment_offset(free_space, num_tracks, 0.0, track_alignment, false, true);
    let spacing = compute_alignment_offset(free_space, num_tracks, 0.0, track_alignment, false, false);
    GridAlignScalars { start_offset: origin + empty_grid_offset, first_offset, spacing, reversed: axis_is_reversed }
}

fn scalars_from_input(input: &GridAlignAxisInput) -> Option<GridAlignScalars> {
    if !input_supported(input) {
        return None;
    }
    Some(compute_scalars(
        input.content_box_size,
        input.padding,
        input.border,
        input.tracks.iter().map(|track| (track.base_size, track.is_collapsed)),
        input.alignment,
        input.axis_is_reversed,
    ))
}

/// Public helper used by the GPU packer.
#[allow(dead_code)]
pub(crate) fn scalars_for_gpu(input: &GridAlignAxisInput) -> Option<GridAlignScalars> {
    scalars_from_input(input)
}

fn apply_scalars_public(input: &GridAlignAxisInput, scalars: GridAlignScalars) -> Vec<f32> {
    record_candidate_call();
    let len = input.tracks.len();
    let mut offsets = vec![0.0f32; len];
    let mut total_offset = scalars.start_offset;
    let mut seen_non_collapsed_track = false;
    for position in 0..len {
        let logical_index = if scalars.reversed { len - 1 - position } else { position };
        let track = &input.tracks[logical_index];
        let is_gutter = position % 2 == 0;
        let is_non_collapsed_track = !is_gutter && !track.is_collapsed;
        let offset = if is_non_collapsed_track {
            if seen_non_collapsed_track { scalars.spacing } else { scalars.first_offset }
        } else {
            0.0
        };
        offsets[logical_index] = total_offset + offset;
        total_offset += offset + track.base_size;
        if is_non_collapsed_track {
            seen_non_collapsed_track = true;
        }
    }
    offsets
}

fn apply_scalars_internal(tracks: &mut [GridTrack], scalars: GridAlignScalars) {
    let len = tracks.len();
    let mut total_offset = scalars.start_offset;
    let mut seen_non_collapsed_track = false;
    for position in 0..len {
        let logical_index = if scalars.reversed { len - 1 - position } else { position };
        let track = &mut tracks[logical_index];
        let is_gutter = position % 2 == 0;
        let is_non_collapsed_track = !is_gutter && !track.is_collapsed;
        let offset = if is_non_collapsed_track {
            if seen_non_collapsed_track { scalars.spacing } else { scalars.first_offset }
        } else {
            0.0
        };
        track.offset = total_offset + offset;
        total_offset += offset + track.base_size;
        if is_non_collapsed_track {
            seen_non_collapsed_track = true;
        }
    }
}

/// Apply the candidate solver to an internal track slice.
pub(super) fn try_align_tracks(
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    tracks: &mut [GridTrack],
    alignment: AlignContent,
    axis_is_reversed: bool,
) -> bool {
    record_candidate_call();
    if !tracks_supported(tracks, content_box_size, padding, border, alignment) {
        return false;
    }
    let scalars = compute_scalars(
        content_box_size,
        padding,
        border,
        tracks.iter().map(|track| (track.base_size, track.is_collapsed)),
        alignment,
        axis_is_reversed,
    );
    apply_scalars_internal(tracks, scalars);
    true
}

/// Capture an axis and try the candidate at the Taffy seam.
pub(in crate::compute::grid) fn try_align_tracks_with_capture(
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    tracks: &mut [GridTrack],
    alignment: AlignContent,
    axis_is_reversed: bool,
) -> bool {
    capture_axis(content_box_size, padding, border, tracks, alignment, axis_is_reversed);
    try_align_tracks(content_box_size, padding, border, tracks, alignment, axis_is_reversed)
}

/// Run the stock alignment stage on one public input.
pub fn solve_axis_stock(input: &GridAlignAxisInput) -> Vec<f32> {
    let mut tracks = tracks_from_input(input);
    align_tracks(
        input.content_box_size,
        input.padding,
        input.border,
        &mut tracks,
        input.alignment,
        input.axis_is_reversed,
    );
    tracks.iter().map(|track| track.offset).collect()
}

/// Run the candidate solver on one public input, returning `None` when unsupported.
pub fn solve_axis_research(input: &GridAlignAxisInput) -> Option<Vec<f32>> {
    let scalars = scalars_from_input(input)?;
    Some(apply_scalars_public(input, scalars))
}

/// Run the candidate with CPU parallelism inside one axis: chunk sums/counts
/// and final offset writes are parallel, while the chunk prefix is serial.
pub fn solve_axis_research_within_unit_parallel(input: &GridAlignAxisInput, threads: usize) -> Option<Vec<f32>> {
    record_candidate_call();
    let scalars = scalars_from_input(input)?;
    let len = input.tracks.len();
    let threads = threads.max(1).min(len);
    let chunk_size = len.div_ceil(threads);
    let partials: Vec<(f32, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..len)
            .step_by(chunk_size)
            .map(|start| {
                let end = (start + chunk_size).min(len);
                scope.spawn(move || {
                    let mut base_sum = 0.0f32;
                    let mut count = 0usize;
                    for position in start..end {
                        let logical = if scalars.reversed { len - 1 - position } else { position };
                        let track = &input.tracks[logical];
                        base_sum += track.base_size;
                        if position % 2 == 1 && !track.is_collapsed {
                            count += 1;
                        }
                    }
                    (base_sum, count)
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("chunk worker panicked")).collect()
    });
    let mut chunk_starts = Vec::with_capacity(partials.len());
    let mut total = scalars.start_offset;
    let mut seen = false;
    for (base_sum, count) in &partials {
        chunk_starts.push((total, seen));
        total += base_sum;
        if *count > 0 {
            if !seen {
                total += scalars.first_offset;
                total += (*count - 1) as f32 * scalars.spacing;
                seen = true;
            } else {
                total += *count as f32 * scalars.spacing;
            }
        }
    }
    let chunk_outputs: Vec<Vec<(usize, f32)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..partials.len())
            .map(|chunk_index| {
                let start = chunk_index * chunk_size;
                let end = (start + chunk_size).min(len);
                let (mut total_offset, mut seen_non_collapsed_track) = chunk_starts[chunk_index];
                scope.spawn(move || {
                    let mut outputs = Vec::with_capacity(end - start);
                    for position in start..end {
                        let logical = if scalars.reversed { len - 1 - position } else { position };
                        let track = &input.tracks[logical];
                        let is_non_collapsed = position % 2 == 1 && !track.is_collapsed;
                        let offset = if is_non_collapsed {
                            if seen_non_collapsed_track { scalars.spacing } else { scalars.first_offset }
                        } else {
                            0.0
                        };
                        outputs.push((logical, total_offset + offset));
                        total_offset += offset + track.base_size;
                        if is_non_collapsed {
                            seen_non_collapsed_track = true;
                        }
                    }
                    outputs
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("chunk output worker panicked")).collect()
    });
    let mut offsets = vec![0.0f32; len];
    for (logical, offset) in chunk_outputs.into_iter().flatten() {
        offsets[logical] = offset;
    }
    Some(offsets)
}

/// Run the research dispatch path (candidate when supported, stock otherwise).
pub fn solve_axis_dispatch(input: &GridAlignAxisInput) -> Vec<f32> {
    solve_axis_research(input).unwrap_or_else(|| solve_axis_stock(input))
}

/// Whether the candidate supports this axis input.
pub fn research_supported(input: &GridAlignAxisInput) -> bool {
    input_supported(input)
}

/// Run the stock stage over a batch of axes.
pub fn solve_batch_stock(inputs: &[GridAlignAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_stock).collect()
}

/// Run the candidate solver over a batch of axes.
pub fn solve_batch_research(inputs: &[GridAlignAxisInput]) -> Vec<Option<Vec<f32>>> {
    inputs.iter().map(solve_axis_research).collect()
}

/// Run the research dispatch path over a batch sequentially.
pub fn solve_batch_dispatch(inputs: &[GridAlignAxisInput]) -> Vec<Vec<f32>> {
    inputs.iter().map(solve_axis_dispatch).collect()
}

/// Run the research dispatch path over a batch using up to `threads` CPU threads.
pub fn solve_batch_dispatch_parallel(inputs: &[GridAlignAxisInput], threads: usize) -> Vec<Vec<f32>> {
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
    content_box_size: f32,
    padding: Line<f32>,
    border: Line<f32>,
    alignment: AlignContent,
    axis_is_reversed: bool,
    supported: bool,
}

/// Prebuilt batch of grid axes for measuring solver cores.
pub struct PreparedGridAlignBatch {
    axes: Vec<PreparedAxis>,
    supported_count: usize,
}

impl PreparedGridAlignBatch {
    /// Build a prepared batch from public inputs.
    pub fn new(inputs: &[GridAlignAxisInput]) -> Self {
        let mut supported_count = 0usize;
        let axes = inputs
            .iter()
            .map(|input| {
                let tracks = tracks_from_input(input);
                let supported =
                    tracks_supported(&tracks, input.content_box_size, input.padding, input.border, input.alignment);
                if supported {
                    supported_count += 1;
                }
                PreparedAxis {
                    tracks,
                    content_box_size: input.content_box_size,
                    padding: input.padding,
                    border: input.border,
                    alignment: input.alignment,
                    axis_is_reversed: input.axis_is_reversed,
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

    /// Reset track offsets to zero.
    pub fn reset(&mut self) {
        for axis in self.axes.iter_mut() {
            for track in axis.tracks.iter_mut() {
                track.offset = 0.0;
            }
        }
    }

    /// Solve every axis with the stock implementation.
    pub fn solve_stock(&mut self) {
        for axis in self.axes.iter_mut() {
            align_tracks(
                axis.content_box_size,
                axis.padding,
                axis.border,
                &mut axis.tracks,
                axis.alignment,
                axis.axis_is_reversed,
            );
        }
    }

    /// Solve every axis with the research dispatch path.
    pub fn solve_research(&mut self) {
        for axis in self.axes.iter_mut() {
            let solved = axis.supported
                && try_align_tracks(
                    axis.content_box_size,
                    axis.padding,
                    axis.border,
                    &mut axis.tracks,
                    axis.alignment,
                    axis.axis_is_reversed,
                );
            if !solved {
                align_tracks(
                    axis.content_box_size,
                    axis.padding,
                    axis.border,
                    &mut axis.tracks,
                    axis.alignment,
                    axis.axis_is_reversed,
                );
            }
        }
    }

    /// Collect the observable track offsets of every axis.
    pub fn outputs(&self) -> Vec<Vec<f32>> {
        self.axes.iter().map(|axis| axis.tracks.iter().map(|track| track.offset).collect()).collect()
    }
}
