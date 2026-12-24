use std::sync::Arc;

/// A device shared by renderers and, optionally, a user interface.
#[derive(Clone)]
pub struct Context {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Compiled once per device and shared by every renderer on it.
    pub(crate) pipelines: Arc<crate::renderer::Pipelines>,
}

#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("no usable GPU: {0}")]
    NoAdapter(#[from] wgpu::RequestAdapterError),
    #[error("could not open the GPU: {0}")]
    NoDevice(#[from] wgpu::RequestDeviceError),
    #[error("{width}×{height} exceeds what this GPU can hold ({limit})")]
    TooLarge {
        width: u32,
        height: u32,
        limit: String,
    },
    #[error("image data does not match its dimensions")]
    BadPixels,
    #[error(transparent)]
    Effect(#[from] crispen_core::engine::plan::EffectError),
    #[error("reading back from the GPU failed: {0}")]
    Readback(String),
}

impl Context {
    /// Open the fastest GPU without a window.
    pub fn headless() -> Result<Self, GpuError> {
        Self::new(
            wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default()),
            None,
        )
    }

    /// Open the fastest GPU that can present to `surface`.
    pub fn new(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        }))?;
        let wanted = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM | wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("crispen"),
                required_features: adapter.features() & wanted,
                // Film scans need buffers and textures beyond the portable defaults.
                required_limits: adapter.limits(),
                ..Default::default()
            }))?;
        tracing::info!(adapter = %adapter.get_info().name, "opened GPU");
        let pipelines = Arc::new(crate::renderer::Pipelines::new(&device));
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            pipelines,
        })
    }

    pub fn name(&self) -> String {
        self.adapter.get_info().name
    }
}
