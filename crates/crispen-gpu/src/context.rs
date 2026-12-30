use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::trouble::Trouble;

/// A device shared by renderers and, optionally, a user interface.
#[derive(Clone)]
pub struct Context {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Compiled once per device and shared by every renderer on it.
    pub(crate) pipelines: Arc<crate::renderer::Pipelines>,
    pub(crate) trouble: Arc<Trouble>,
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
    #[error("the memory of the graphics card is full; closing other programs that use it helps")]
    OutOfMemory,
    #[error("the graphics card reported an error: {0}")]
    Failed(String),
    #[error("reading back from the GPU failed: {0}")]
    Readback(String),
}

/// wgpu asks its users to accept that experimental features may have mistakes.
#[allow(unsafe_code)]
fn experimental() -> wgpu::ExperimentalFeatures {
    // SAFETY: only shaders of this library use one, the matrix units, and stay inside their
    // buffers without the checks that wgpu cannot make there.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

impl Context {
    /// The program's one way into the graphics drivers, set up by wgpu's
    /// environment variables the first time and then kept until the program ends.
    ///
    /// Drivers and their loader share data between instances, and tests have
    /// crashed inside them while several threads opened and closed their own.
    /// For the same reason debug builds do not name objects in the driver, as
    /// wgpu would by default, unless `WGPU_DEBUG=1` asks for it.
    pub fn instance() -> wgpu::Instance {
        static SHARED: OnceLock<wgpu::Instance> = OnceLock::new();
        let open = || {
            let mut flags = wgpu::InstanceFlags::default();
            flags.remove(wgpu::InstanceFlags::DEBUG);
            let descriptor = wgpu::InstanceDescriptor {
                flags,
                // Surfaces bring that of their window.
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            };
            wgpu::Instance::new(descriptor.with_env())
        };
        SHARED.get_or_init(open).clone()
    }

    /// Open the fastest GPU without a window.
    pub fn headless() -> Result<Self, GpuError> {
        Self::new(Self::instance(), None)
    }

    /// Open the fastest GPU that can present to `surface`, usually with an
    /// [`instance`](Self::instance) from here.
    pub fn new(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        // One device at a time, see `instance`.
        static OPENING: Mutex<()> = Mutex::new(());
        let opening = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))?;
        let wanted = wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::SHADER_F16
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("crispen"),
                required_features: adapter.features() & wanted,
                // Film scans need buffers and textures beyond the portable defaults.
                required_limits: adapter.limits(),
                experimental_features: experimental(),
                ..Default::default()
            }))?;
        drop(opening);
        tracing::info!(adapter = %adapter.get_info().name, "opened GPU");
        let trouble = Arc::new(Trouble::default());
        let noted = trouble.clone();
        device.on_uncaptured_error(Arc::new(move |e| noted.note(e)));
        let pipelines = Arc::new(crate::renderer::Pipelines::new(&device));
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            pipelines,
            trouble,
        })
    }

    /// How many invocations multiply matrices together, on graphics cards with units for
    /// 16×16 numbers in half precision that are added up in single precision.
    pub(crate) fn matrix_units(&self) -> Option<u32> {
        use wgpu::{CooperativeScalarType as Type, Features};
        let needed = Features::EXPERIMENTAL_COOPERATIVE_MATRIX | Features::SHADER_F16;
        let kinds = self.adapter.cooperative_matrix_properties();
        let fits = kinds.iter().any(|k| {
            [k.m_size, k.n_size, k.k_size] == [16; 3]
                && (k.ab_type, k.cr_type) == (Type::F16, Type::F32)
        });
        let together = self.adapter.get_info().subgroup_max_size;
        // An invocation has at least one of the 64 groups of four in 16×16.
        let known = matches!(together, 8 | 16 | 32 | 64);
        // What a group of them shares, see `matrices.wgsl`.
        let room = self.device.limits().max_compute_workgroup_storage_size >= 64 * 64 * 4 + 16;
        (self.device.features().contains(needed) && fits && known && room).then_some(together)
    }

    pub fn name(&self) -> String {
        self.adapter.get_info().name
    }
}
