//! Shared GPU research lab: headless device creation, buffer marshalling,
//! timestamp-query timing, and wgpu bind-group helpers used by GPU subjects.
#![allow(clippy::missing_docs_in_private_items)]

use std::sync::mpsc;
use std::vec::Vec;
use wgpu::util::DeviceExt as _;

/// A headless wgpu device, queue, and optional timestamp query set.
pub(crate) struct GpuLab {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    query_set: Option<wgpu::QuerySet>,
}

impl GpuLab {
    /// Create a headless high-performance device with timestamps when available.
    pub(crate) fn new(label: &str) -> Result<Self, String> {
        Self::new_with_timestamp_count(label, 2)
    }

    /// Create a headless high-performance device with `timestamp_count` timestamp slots.
    pub(crate) fn new_with_timestamp_count(label: &str, timestamp_count: u32) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|error| format!("request_adapter failed: {error}"))?;
        let has_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some(label),
            required_features: if has_timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            ..Default::default()
        }))
        .map_err(|error| format!("request_device failed: {error}"))?;

        let query_set = if has_timestamps {
            Some(device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("research_gpu_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: timestamp_count,
            }))
        } else {
            None
        };

        Ok(Self { device, queue, query_set })
    }

    /// Whether timestamp queries are available on this device.
    pub(crate) fn has_timestamps(&self) -> bool {
        self.query_set.is_some()
    }

    /// Timestamp writes for a compute pass when timing is requested and supported.
    pub(crate) fn timestamp_writes(&self, enabled: bool) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.timestamp_writes_pair(enabled, 0)
    }

    /// Timestamp writes for the timestamp pair starting at `first_index`.
    pub(crate) fn timestamp_writes_pair(
        &self,
        enabled: bool,
        first_index: u32,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if !enabled {
            return None;
        }
        self.query_set.as_ref().map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(first_index),
            end_of_pass_write_index: Some(first_index + 1),
        })
    }

    /// Encode timestamp resolve/copy commands and return the readback buffer.
    pub(crate) fn encode_timestamp_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        enabled: bool,
    ) -> Option<wgpu::Buffer> {
        self.encode_timestamp_resolve_pairs(encoder, enabled, 1)
    }

    /// Encode resolve/copy commands for `pair_count` timestamp pairs.
    pub(crate) fn encode_timestamp_resolve_pairs(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        enabled: bool,
        pair_count: u32,
    ) -> Option<wgpu::Buffer> {
        if !enabled {
            return None;
        }
        let query_set = self.query_set.as_ref()?;
        let query_count = pair_count * 2;
        let bytes = query_count as u64 * 8;
        let resolve_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("research_gpu_timestamp_resolve"),
            size: 256,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("research_gpu_timestamp_readback"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(query_set, 0..query_count, &resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, bytes);
        Some(readback_buffer)
    }

    /// Request an asynchronous mapping of the whole buffer for reading.
    pub(crate) fn request_map(buffer: &wgpu::Buffer) -> mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let (sender, receiver) = mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        receiver
    }

    /// Wait for mapping, read `byte_len` bytes as `f32`s, and unmap.
    pub(crate) fn map_f32_buffer(
        &self,
        buffer: &wgpu::Buffer,
        byte_len: usize,
        receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> Vec<f32> {
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("device poll failed");
        receiver.recv().expect("map_async callback channel closed").expect("buffer mapping failed");
        let mapped = {
            let range = buffer.slice(..byte_len as u64).get_mapped_range().expect("mapped range available");
            bytes_to_f32s(&range)
        };
        buffer.unmap();
        mapped
    }

    /// Read the two timestamps from a resolved readback buffer in nanoseconds.
    pub(crate) fn read_timestamps(
        &self,
        readback_buffer: &wgpu::Buffer,
        receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> Option<f64> {
        self.read_timestamp_pairs(readback_buffer, receiver, 1)?.first().copied()
    }

    /// Read `pair_count` timestamp pairs in nanoseconds.
    pub(crate) fn read_timestamp_pairs(
        &self,
        readback_buffer: &wgpu::Buffer,
        receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        pair_count: u32,
    ) -> Option<Vec<f64>> {
        receiver.recv().ok()?.ok()?;
        let byte_len = pair_count as usize * 16;
        let timestamps: Vec<u64> = {
            let mapped_range =
                readback_buffer.slice(..byte_len as u64).get_mapped_range().expect("timestamp range available");
            mapped_range
                .chunks_exact(8)
                .map(|chunk| u64::from_ne_bytes(chunk.try_into().expect("timestamp word")))
                .collect()
        };
        readback_buffer.unmap();
        let period = f64::from(self.queue.get_timestamp_period());
        Some(timestamps.chunks_exact(2).map(|pair| pair[1].wrapping_sub(pair[0]) as f64 * period).collect())
    }

    /// Create a 4-byte-aligned, zero-padded storage/other buffer from bytes.
    pub(crate) fn create_storage_buffer(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = bytes.len().max(4) as u64;
        let aligned = size.div_ceil(4) * 4;
        let mut padded = bytes.to_vec();
        padded.resize(aligned as usize, 0);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage,
        })
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn bind_group_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}

#[allow(dead_code)]
pub(crate) fn bind_group_entry_slice(
    binding: u32,
    buffer: &wgpu::Buffer,
    offset_bytes: usize,
    size_bytes: usize,
) -> wgpu::BindGroupEntry<'_> {
    let size = core::num::NonZeroU64::new(size_bytes.max(4) as u64);
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: offset_bytes as u64, size }),
    }
}

pub(crate) fn f32s_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

pub(crate) fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect()
}
