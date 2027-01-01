//! The desktop window and its events.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crispen::gpu::{Context, wgpu};
use crispen_rpc::Shared;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key as WinitKey, NamedKey};
use winit::window::{CursorIcon, Icon, Window, WindowId};

use crate::app::{Next, Shell};
use crate::gfx::HDR_FORMAT;
use crate::ui::{Cursor, Input, Key, Mods};

pub struct Options {
    /// Media or a project to open.
    pub files: Vec<PathBuf>,
    /// Serve the agent API on this port from the start.
    pub rpc: Option<u16>,
}

struct Open {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// Format for display code values.
    plain: wgpu::TextureFormat,
    ctx: Context,
    shell: Shell,
}

struct Desktop {
    options: Option<Options>,
    open: Option<Open>,
    input: Input,
    start: Instant,
    /// Frames still to draw after the last input, so that menus and hover
    /// states catch up.
    settle: u32,
    /// Files arrive one by one, but belong together.
    dropped: Vec<PathBuf>,
    failed: Option<String>,
}

pub fn run(options: Options) -> Result<(), String> {
    let events = EventLoop::new().map_err(|e| format!("no display: {e}"))?;
    let mut d = Desktop {
        options: Some(options),
        open: None,
        input: Input::default(),
        start: Instant::now(),
        settle: 0,
        dropped: Vec::new(),
        failed: None,
    };
    let ended = events.run_app(&mut d);
    if let Some(o) = &mut d.open {
        o.shell.close();
    }
    ended.map_err(|e| e.to_string())?;
    d.failed.map_or(Ok(()), Err)
}

fn icon() -> Option<Icon> {
    let picture = image::load_from_memory(include_bytes!("../assets/icon.png"))
        .ok()?
        .into_rgba8();
    let (w, h) = picture.dimensions();
    Icon::from_rgba(picture.into_raw(), w, h).ok()
}

impl Open {
    fn new(el: &ActiveEventLoop, options: Options) -> Result<Self, String> {
        let attributes = Window::default_attributes()
            .with_title("Crispen")
            .with_window_icon(icon())
            .with_inner_size(LogicalSize::new(1680.0, 980.0))
            .with_min_inner_size(LogicalSize::new(1180.0, 720.0));
        // Desktops find the menu entry by this name.
        #[cfg(target_os = "linux")]
        let attributes = {
            use winit::platform::{wayland, x11};
            let attributes =
                x11::WindowAttributesExtX11::with_name(attributes, "crispen", "crispen");
            wayland::WindowAttributesExtWayland::with_name(attributes, "crispen", "crispen")
        };
        let window = Arc::new(el.create_window(attributes).map_err(|e| e.to_string())?);
        let instance = Context::instance();
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let ctx = Context::new(instance, Some(&surface)).map_err(|e| e.to_string())?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&ctx.adapter, size.width.max(1), size.height.max(1))
            .ok_or("the GPU cannot draw to this window")?;
        // Pictures are already encoded for the display. An sRGB surface would
        // encode them a second time.
        let formats = surface.get_capabilities(&ctx.adapter).formats;
        let plain = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        config.format = plain
            .into_iter()
            .find(|f| formats.contains(f))
            .ok_or("the display offers no plain 8-bit surface")?;
        config.view_formats.clear();
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 1;
        let watch = ctx.watch();
        surface.configure(&ctx.device, &config);
        let session = crispen::Session::with_engine(crispen::Engine::on_gpu(&ctx));
        let session: Shared = Arc::new(std::sync::Mutex::new(session));
        let mut shell = Shell::new(&ctx, config.format, session);
        ctx.check(watch).map_err(|e| e.to_string())?;
        // On these systems the surface has a defined brightness (scRGB).
        // Metal's does not, because wgpu leaves its color space unset.
        let backend = ctx.adapter.get_info().backend;
        let defined = matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12);
        shell.app.hdr.offered = defined && formats.contains(&HDR_FORMAT);
        match crispen::Keeper::new(&crispen::recovery_folder()) {
            Ok(k) => shell.app.keep_copies(k),
            Err(e) => tracing::warn!("no copies of unsaved work: {e}"),
        }
        if let Some(file) = crate::surface::settings_file()
            && let Err(e) = shell.app.surface.open(file)
        {
            shell.app.say(e);
        }
        let waiting = Arc::downgrade(&window);
        shell.app.surface.listen(move || {
            if let Some(w) = waiting.upgrade() {
                w.request_redraw();
            }
        });
        if !options.files.is_empty() {
            shell.drop_files(options.files);
        }
        if let Some(port) = options.rpc {
            shell.app.rpc_port = port;
            shell.app.serve(true);
        }
        Ok(Self {
            window,
            surface,
            plain: config.format,
            config,
            ctx,
            shell,
        })
    }

    fn draw(&mut self, input: &Input) -> Next {
        let format = if self.shell.app.hdr.on {
            HDR_FORMAT
        } else {
            self.plain
        };
        if self.config.format != format {
            self.config.format = format;
            self.surface.configure(&self.ctx.device, &self.config);
            self.shell.set_format(format);
        }
        use wgpu::CurrentSurfaceTexture as Now;
        let frame = match self.surface.get_current_texture() {
            Now::Success(f) | Now::Suboptimal(f) => f,
            Now::Outdated | Now::Lost => {
                self.surface.configure(&self.ctx.device, &self.config);
                return Next::Soon;
            }
            // Occluded or busy; try again shortly.
            Now::Timeout | Now::Occluded => return Next::After(0.05),
            // Its pictures could not be made, probably for want of memory.
            Now::Validation => {
                self.surface.configure(&self.ctx.device, &self.config);
                return Next::After(0.5);
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let size = [self.config.width, self.config.height];
        let next = self
            .shell
            .frame(input, &view, size, self.window.scale_factor() as f32);
        self.window.pre_present_notify();
        self.ctx.queue.present(frame);
        self.window.set_cursor(match self.shell.cursor() {
            Cursor::Arrow => CursorIcon::Default,
            Cursor::Hand => CursorIcon::Pointer,
            Cursor::Drag => CursorIcon::EwResize,
            Cursor::Text => CursorIcon::Text,
            Cursor::Cross => CursorIcon::Crosshair,
            Cursor::Move => CursorIcon::Move,
        });
        next
    }
}

impl ApplicationHandler for Desktop {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if let Some(options) = self.options.take() {
            match Open::new(el, options) {
                Ok(o) => {
                    o.window.request_redraw();
                    self.open = Some(o);
                }
                Err(e) => {
                    self.failed = Some(e);
                    el.exit();
                }
            }
        }
    }

    fn new_events(&mut self, _: &ActiveEventLoop, cause: StartCause) {
        if let (StartCause::ResumeTimeReached { .. }, Some(o)) = (cause, &self.open) {
            o.window.request_redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(o) = &mut self.open else { return };
        let i = &mut self.input;
        match event {
            WindowEvent::RedrawRequested => {
                if !self.dropped.is_empty() {
                    o.shell.drop_files(std::mem::take(&mut self.dropped));
                }
                i.time = self.start.elapsed().as_secs_f64();
                let next = o.draw(i);
                (i.pressed, i.released, i.wheel) = ([false; 3], [false; 3], 0.0);
                i.keys.clear();
                i.text.clear();
                if o.shell.app.quit {
                    el.exit();
                }
                self.settle = self.settle.saturating_sub(1);
                match next {
                    _ if self.settle > 0 => o.window.request_redraw(),
                    Next::Soon => o.window.request_redraw(),
                    Next::After(t) => el.set_control_flow(ControlFlow::WaitUntil(
                        Instant::now() + Duration::from_secs_f64(t),
                    )),
                    Next::Idle => el.set_control_flow(ControlFlow::Wait),
                }
                return;
            }
            WindowEvent::Resized(size) => {
                (o.config.width, o.config.height) = (size.width.max(1), size.height.max(1));
                o.surface.configure(&o.ctx.device, &o.config);
            }
            WindowEvent::CloseRequested => o.shell.app.request_quit(),
            WindowEvent::DroppedFile(p) => self.dropped.push(p),
            WindowEvent::CursorMoved { position, .. } => {
                let p = position.to_logical::<f32>(o.window.scale_factor());
                i.mouse = [p.x, p.y];
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let b = match button {
                    MouseButton::Left => 0,
                    MouseButton::Right => 1,
                    MouseButton::Middle => 2,
                    _ => return,
                };
                let down = state == ElementState::Pressed;
                // A press and release between two frames must not be merged.
                if !down && i.pressed[b] {
                    i.time = self.start.elapsed().as_secs_f64();
                    o.draw(i);
                    (i.pressed, i.wheel) = ([false; 3], 0.0);
                    i.keys.clear();
                    i.text.clear();
                }
                i.down[b] = down;
                (if down {
                    &mut i.pressed
                } else {
                    &mut i.released
                })[b] = true;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                i.wheel += match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
            }
            WindowEvent::ModifiersChanged(m) => {
                let m = m.state();
                i.mods = Mods {
                    ctrl: m.control_key() || m.super_key(),
                    shift: m.shift_key(),
                    alt: m.alt_key(),
                };
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                let key = match &event.logical_key {
                    WinitKey::Named(n) => match n {
                        NamedKey::Enter => Some(Key::Enter),
                        NamedKey::Escape => Some(Key::Escape),
                        NamedKey::Backspace => Some(Key::Backspace),
                        NamedKey::Delete => Some(Key::Delete),
                        NamedKey::ArrowLeft => Some(Key::Left),
                        NamedKey::ArrowRight => Some(Key::Right),
                        NamedKey::ArrowUp => Some(Key::Up),
                        NamedKey::ArrowDown => Some(Key::Down),
                        NamedKey::Home => Some(Key::Home),
                        NamedKey::End => Some(Key::End),
                        NamedKey::Space => Some(Key::Space),
                        NamedKey::Tab => Some(Key::Tab),
                        _ => None,
                    },
                    WinitKey::Character(c) => c
                        .chars()
                        .next()
                        .and_then(|c| c.to_lowercase().next())
                        .map(Key::Char),
                    _ => None,
                };
                i.keys.extend(key.map(|k| (k, i.mods)));
                if !i.mods.ctrl && !i.mods.alt {
                    i.text.extend(event.text.iter().flat_map(|t| t.chars()));
                }
            }
            _ => return,
        }
        self.settle = 3;
        o.window.request_redraw();
    }
}
