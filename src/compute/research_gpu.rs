//! Shared GPU research lab: headless device creation, buffer marshalling,
//! timestamp-query timing, and wgpu bind-group helpers used by GPU subjects.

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
                count: 2,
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
        if !enabled {
            return None;
        }
        self.query_set.as_ref().map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    /// Encode timestamp resolve/copy commands and return the readback buffer.
    pub(crate) fn encode_timestamp_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        enabled: bool,
    ) -> Option<wgpu::Buffer> {
        if !enabled {
            return None;
        }
        let query_set = self.query_set.as_ref()?;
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
        encoder.resolve_query_set(query_set, 0..2, &resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, 16);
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
        receiver.recv().ok()?.ok()?;
        let timestamps = {
            let mapped_range = readback_buffer.slice(..16).get_mapped_range().expect("timestamp range available");
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&mapped_range);
            [
                u64::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]),
                u64::from_ne_bytes([
                    bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
                ]),
            ]
        };
        readback_buffer.unmap();
        let ticks = timestamps[1].wrapping_sub(timestamps[0]);
        Some(ticks as f64 * f64::from(self.queue.get_timestamp_period()))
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
