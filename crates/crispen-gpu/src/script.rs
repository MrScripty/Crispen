//! Runs color scripts as compute shaders of their own.

use std::sync::Arc;

use crispen_core::script::Script;
use wgpu::util::DeviceExt as _;

use crate::context::Context;

/// Built scripts to keep.
const MOST: usize = 32;
const GROUP: u32 = 8;

struct Ready {
    key: u64,
    pipeline: wgpu::ComputePipeline,
    data: wgpu::Buffer,
}

/// The scripts that were used last, built for the graphics card.
#[derive(Default)]
pub struct Scripts {
    list: Vec<Ready>,
}

impl Scripts {
    fn get(&mut self, ctx: &Context, script: &Script) -> &Ready {
        let ready = match self.list.iter().position(|r| r.key == script.key) {
            Some(i) => self.list.remove(i),
            None => build(ctx, script),
        };
        if self.list.len() >= MOST {
            self.list.remove(0);
        }
        self.list.push(ready);
        self.list.last().expect("just added")
    }

    /// Hand in a script's work. `views` are the picture, the key and the result.
    pub fn run(
        &mut self,
        ctx: &Context,
        encoder: &mut wgpu::CommandEncoder,
        script: &Arc<Script>,
        uniform: &[u32],
        views: [&wgpu::TextureView; 3],
        [w, h]: [u32; 2],
    ) {
        let uniform = wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        };
        let uniform = ctx.device.create_buffer_init(&uniform);
        let ready = self.get(ctx, script);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let view = |i: usize| wgpu::BindingResource::TextureView(views[i]);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &ready.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, uniform.as_entire_binding()),
                entry(1, ready.data.as_entire_binding()),
                entry(2, view(0)),
                entry(3, view(1)),
                entry(4, view(2)),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&ready.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
    }
}

fn build(ctx: &Context, script: &Script) -> Ready {
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(script.shader.as_str().into()),
    });
    let read = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let picture = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: false },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let output = wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: wgpu::TextureFormat::Rgba32Float,
        view_dimension: wgpu::TextureViewDimension::D2,
    };
    // Scripts do not use all of them, so the layout cannot be told from the shader.
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            read(0, buffer(wgpu::BufferBindingType::Uniform)),
            read(
                1,
                buffer(wgpu::BufferBindingType::Storage { read_only: true }),
            ),
            read(2, picture),
            read(3, picture),
            read(4, output),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        bind_group_layouts: &[Some(&layout)],
        ..Default::default()
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(script.data()),
        usage: wgpu::BufferUsages::STORAGE,
    });
    Ready {
        key: script.key,
        pipeline,
        data,
    }
}
