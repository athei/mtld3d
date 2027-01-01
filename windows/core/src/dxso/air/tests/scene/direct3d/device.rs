//! A device of D3D9 that draws two shaders into float targets.

use std::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    mem::ManuallyDrop,
    ops::Range,
    ptr::{NonNull, null, null_mut},
};

use mtld3d_types::{
    D3DCLEAR_TARGET, D3DCMP_ALWAYS, D3DCREATE_HARDWARE_VERTEXPROCESSING,
    D3DCREATE_SOFTWARE_VERTEXPROCESSING, D3DCULL_NONE, D3DDECL_END, D3DDECLMETHOD_DEFAULT,
    D3DDECLTYPE_FLOAT4, D3DDECLUSAGE_POSITION, D3DDEVTYPE_HAL, D3DFMT_A8R8G8B8,
    D3DFMT_A32B32G32R32F, D3DFMT_D24S8, D3DLOCK_READONLY, D3DLOCKED_BOX, D3DLOCKED_RECT,
    D3DMULTISAMPLE_4_SAMPLES, D3DPOOL_DEFAULT, D3DPOOL_MANAGED, D3DPOOL_SYSTEMMEM,
    D3DPRESENT_PARAMETERS, D3DPT_POINTLIST, D3DPT_TRIANGLELIST, D3DRS_ALPHABLENDENABLE,
    D3DRS_CULLMODE, D3DRS_POINTSIZE, D3DRS_POINTSIZE_MAX, D3DRS_POINTSIZE_MIN,
    D3DRS_SCISSORTESTENABLE, D3DRS_ZENABLE, D3DRS_ZFUNC, D3DSAMP_ADDRESSU, D3DSAMP_ADDRESSV,
    D3DSAMP_ADDRESSW, D3DSAMP_MAGFILTER, D3DSAMP_MINFILTER, D3DSAMP_MIPFILTER, D3DSBT_ALL,
    D3DTADDRESS_WRAP, D3DTEXF_NONE, D3DTEXF_POINT, D3DTSS_BUMPENVLOFFSET, D3DTSS_BUMPENVLSCALE,
    D3DTSS_BUMPENVMAT00, D3DTSS_BUMPENVMAT01, D3DTSS_BUMPENVMAT10, D3DTSS_BUMPENVMAT11,
    D3DUSAGE_RENDERTARGET, D3DVERTEXELEMENT9, D3DVERTEXTEXTURESAMPLER0, D3DVIEWPORT9,
    IDirect3D9Vtbl, IDirect3DCubeTexture9Vtbl, IDirect3DDevice9Vtbl, IDirect3DShaderValidator9Vtbl,
    IDirect3DStateBlock9Vtbl, IDirect3DSurface9Vtbl, IDirect3DTexture9Vtbl,
    IDirect3DVolumeTexture9Vtbl, MAX_VERTEX_SHADER_CONST,
};

use super::super::{
    super::{
        image::{CLEAR, Image, PIXEL_BYTES},
        program::{MOV, Program, c, o, oc, v},
        reference::fixed::calls::Call,
    },
    COLORS, Inputs, SLOTS,
};
use crate::dxso::DeclUsage;

/// The version `Direct3DCreate9` is asked for.
const SDK_VERSION: u32 = 32;
/// The start of what a failed test says about a shader a device does not take.
pub const REFUSED: &str = "REFUSED";
/// The device type of the reference rasterizer.
const REFERENCE: u32 = 2;
/// `D3DCREATE_FPU_PRESERVE`: the tests keep the rounding of the thread.
const PRESERVE_FPU: u32 = 2;
/// `D3DSWAPEFFECT_DISCARD`.
const DISCARD: u32 = 1;
/// Slots of the pixel stage, and of the vertex stage behind them.
const VERTEX_SLOTS: usize = 4;
/// `LOAD_LIBRARY_SEARCH_SYSTEM32`: a `d3d9.dll` of this project is not meant.
const SYSTEM_DIRECTORY: u32 = 0x800;

// The runner of the tests has the import libraries of neither, and a crate of
// this workspace builds a `d3d9.dll` of its own.
#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[link(name = "user32", kind = "raw-dylib")]
unsafe extern "system" {
    fn CreateWindowExA(
        extended_style: u32,
        class: *const c_char,
        name: *const c_char,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: *mut c_void,
        menu: *mut c_void,
        instance: *mut c_void,
        parameter: *mut c_void,
    ) -> *mut c_void;
    fn DestroyWindow(window: *mut c_void) -> i32;
}

/// The first entries of every table of functions.
#[repr(C)]
struct Unknown {
    query_interface: *const c_void,
    add_ref: *const c_void,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// An object of D3D9 with the table of functions `V`, released at the end.
struct Object<V> {
    pointer: NonNull<c_void>,
    table: PhantomData<V>,
}

impl<V> Object<V> {
    /// Take over an object a call returned with its code.
    fn new(what: &str, code: i32, pointer: *mut c_void) -> Result<Self, String> {
        let pointer = NonNull::new(pointer).filter(|_| code >= 0);
        let pointer = pointer.ok_or_else(|| format!("{what}: {code:#010X}"))?;
        Ok(Self {
            pointer,
            table: PhantomData,
        })
    }

    const fn raw(&self) -> *mut c_void {
        self.pointer.as_ptr()
    }

    /// The object with the table of the interface it was made as.
    const fn known_as<T>(&self) -> ManuallyDrop<Object<T>> {
        ManuallyDrop::new(Object {
            pointer: self.pointer,
            table: PhantomData,
        })
    }

    const fn functions(&self) -> &V {
        // SAFETY: an object starts with the pointer to its table, which lives as long.
        unsafe { self.pointer.cast::<&V>().as_ref() }
    }
}

impl<V> Drop for Object<V> {
    fn drop(&mut self) {
        // SAFETY: every table starts with the three functions of `IUnknown`.
        let functions = unsafe { *self.pointer.cast::<&Unknown>().as_ref() };
        // SAFETY: the reference taken over in `new` goes back once.
        unsafe { (functions.release)(self.raw()) };
    }
}

/// Call a function of an [`Object`] by its name in the table.
macro_rules! call {
    ($object:expr, $function:ident $(, $argument:expr)* $(,)?) => {{
        let object = &$object;
        let function = object.functions().$function;
        // SAFETY: the object is alive, and what the pointers among the arguments
        // name is as large as the function reads or writes.
        unsafe { function(object.raw() $(, $argument)*) }
    }};
}

fn require(what: &str, code: i32) -> Result<(), String> {
    if code < 0 {
        Err(format!("{what}: {code:#010X}"))
    } else {
        Ok(())
    }
}

/// A function of the `d3d9.dll` of Windows.
fn exported(name: &CStr) -> Option<NonNull<c_void>> {
    // SAFETY: the name ends with a zero, and the library stays loaded.
    let library = unsafe { LoadLibraryExA(c"d3d9.dll".as_ptr(), null_mut(), SYSTEM_DIRECTORY) };
    // SAFETY: the name ends with a zero; the call takes a missing library.
    NonNull::new(unsafe { GetProcAddress(library, name.as_ptr()) })
}

/// A square surface.
///
/// The reference rasterizer has none of floats outside a texture.
fn surface(
    device: &Object<IDirect3DDevice9Vtbl>,
    format: u32,
    usage: u32,
    pool: u32,
    side: u32,
) -> Result<Surface, String> {
    let mut texture = null_mut();
    let to = &raw mut texture;
    let none = null_mut();
    let code = call!(
        device,
        create_texture,
        side,
        side,
        1,
        usage,
        format,
        pool,
        to,
        none
    );
    let texture = Object::<IDirect3DTexture9Vtbl>::new("CreateTexture", code, texture)?;
    let mut surface = null_mut();
    let code = call!(texture, get_surface_level, 0, &raw mut surface);
    Object::new("GetSurfaceLevel", code, surface)
}

/// Two shaders with all they read. The fixed-function pipeline does the work of a missing one.
pub struct Draw<'a> {
    pub vertex: Option<&'a [u32]>,
    pub pixel: Option<&'a [u32]>,
    pub elements: &'a [D3DVERTEXELEMENT9],
    pub vertices: &'a [f32],
    /// Floats from one vertex to the next.
    pub stride: usize,
    pub is_points: bool,
    /// Width and height of the viewport every point has for itself; else all have the target.
    pub tile: Option<usize>,
    /// The bound targets, one bit each. The others stay as they are.
    pub targets: u8,
    /// The textures of the pixel stage; the vertex stage has the first ones.
    pub images: [Option<Image>; SLOTS],
    pub inputs: &'a Inputs,
    /// The states of this draw alone, in lists one after the other.
    pub calls: &'a [&'a [Call]],
    /// Whether the draw has a depth buffer, which it always passes.
    pub has_depth: bool,
}

/// The pixels of every target.
pub struct Answer(pub Vec<Vec<[f32; 4]>>);

type Surface = Object<IDirect3DSurface9Vtbl>;
type Shader = Object<Unknown>;

/// A device with its targets.
pub struct Device {
    name: &'static str,
    functions: Object<IDirect3DDevice9Vtbl>,
    targets: Vec<Surface>,
    copy: Surface,
    /// Width and height of the targets.
    side: usize,
    /// The float constants of a vertex shader.
    ///
    /// Only a device that runs the vertex shaders in software has more than 256.
    rows: u32,
    /// Outlives the device, whose fields are dropped first.
    _window: Window,
}

/// A window nobody sees, which a device belongs to.
struct Window(*mut c_void);

impl Window {
    fn new() -> Self {
        const SIDE: i32 = 64;
        let none = null_mut();
        let class = c"STATIC".as_ptr();
        // SAFETY: the names end with a zero, and the class is one of Windows.
        let window = unsafe {
            CreateWindowExA(0, class, class, 0, 0, 0, SIDE, SIDE, none, none, none, none)
        };
        assert!(!window.is_null(), "no window");
        Self(window)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the thread that made the window destroys it once.
        unsafe { DestroyWindow(self.0) };
    }
}

impl Device {
    /// The hardware device, which is WARP where there is no GPU.
    pub fn warp(side: usize, rows: u32) -> Self {
        let device = Self::new("WARP", D3DDEVTYPE_HAL, side, rows);
        device.unwrap_or_else(|error| panic!("no device with {rows} constants: {error}"))
    }

    /// The reference rasterizer; `Err` with the reason where the Windows has none.
    pub fn reference(side: usize, rows: u32) -> Result<Self, String> {
        Self::new("REF", REFERENCE, side, rows)
    }

    fn new(name: &'static str, kind: u32, size: usize, rows: u32) -> Result<Self, String> {
        let processing = if rows > MAX_VERTEX_SHADER_CONST {
            D3DCREATE_SOFTWARE_VERTEXPROCESSING
        } else {
            D3DCREATE_HARDWARE_VERTEXPROCESSING
        };
        let create = exported(c"Direct3DCreate9").ok_or("no d3d9.dll")?;
        // SAFETY: the export has this signature.
        let create = unsafe {
            std::mem::transmute::<*mut c_void, unsafe extern "system" fn(u32) -> *mut c_void>(
                create.as_ptr(),
            )
        };
        // SAFETY: the version is the one of the header.
        let direct3d = unsafe { create(SDK_VERSION) };
        let direct3d = Object::<IDirect3D9Vtbl>::new("Direct3DCreate9", 0, direct3d)?;
        let width = u32::try_from(size).expect("a small target");
        let window = Window::new();
        let mut parameters = D3DPRESENT_PARAMETERS {
            back_buffer_width: width,
            back_buffer_height: width,
            back_buffer_format: 0,
            back_buffer_count: 1,
            multi_sample_type: 0,
            multi_sample_quality: 0,
            swap_effect: DISCARD,
            device_window: window.0.expose_provenance(),
            windowed: 1,
            enable_auto_depth_stencil: 0,
            auto_depth_stencil_format: 0,
            flags: 0,
            full_screen_refresh_rate_in_hz: 0,
            presentation_interval: 0,
        };
        let mut device = null_mut();
        let code = call!(
            direct3d,
            create_device,
            0,
            kind,
            window.0,
            processing | PRESERVE_FPU,
            (&raw mut parameters).cast(),
            &raw mut device,
        );
        let device = Object::<IDirect3DDevice9Vtbl>::new("CreateDevice", code, device)?;
        let format = D3DFMT_A32B32G32R32F;
        let (usage, pool) = (D3DUSAGE_RENDERTARGET, D3DPOOL_DEFAULT);
        let targets = (0..COLORS).map(|_| surface(&device, format, usage, pool, width));
        let targets = targets.collect::<Result<_, String>>()?;
        let copy = surface(&device, format, 0, D3DPOOL_SYSTEMMEM, width)?;
        let device = Self {
            name,
            functions: device,
            targets,
            copy,
            side: size,
            rows,
            _window: window,
        };
        device.set_states()?;
        Ok(device)
    }

    fn set_states(&self) -> Result<(), String> {
        let one = 1.0_f32.to_bits();
        let states = [
            (D3DRS_CULLMODE, D3DCULL_NONE),
            (D3DRS_ZENABLE, 0),
            (D3DRS_ALPHABLENDENABLE, 0),
            (D3DRS_POINTSIZE, one),
            (D3DRS_POINTSIZE_MIN, one),
            (D3DRS_POINTSIZE_MAX, one),
        ];
        for (state, value) in states {
            let code = call!(self.functions, set_render_state, state, value);
            require("SetRenderState", code)?;
        }
        let repeated = [D3DSAMP_ADDRESSU, D3DSAMP_ADDRESSV, D3DSAMP_ADDRESSW];
        let repeated = repeated.map(|state| (state, D3DTADDRESS_WRAP));
        let points = [D3DSAMP_MINFILTER, D3DSAMP_MAGFILTER, D3DSAMP_MIPFILTER];
        let points = points.map(|state| (state, D3DTEXF_POINT));
        for slot in slots() {
            for (state, value) in repeated.into_iter().chain(points) {
                let code = call!(self.functions, set_sampler_state, slot, state, value);
                require("SetSamplerState", code)?;
            }
        }
        Ok(())
    }

    /// Fail with the reason unless the device takes both shaders.
    pub fn accept(&self, draw: &Draw<'_>) -> Result<(), String> {
        for (is_vertex, tokens) in [(true, draw.vertex), (false, draw.pixel)] {
            if let Some(tokens) = tokens {
                self.accept_shader(is_vertex, tokens)?;
            }
        }
        Ok(())
    }

    /// Fail with the reason unless the device takes a shader.
    pub fn accept_shader(&self, is_vertex: bool, tokens: &[u32]) -> Result<(), String> {
        let result = self.shader(is_vertex, tokens).map(drop);
        result.map_err(|error| {
            let stage = if is_vertex { "vertex" } else { "pixel" };
            let reasons = refusals(tokens).join("; ");
            format!("{REFUSED} {} {stage}: {error}: {reasons}", self.name)
        })
    }

    fn shader(&self, is_vertex: bool, tokens: &[u32]) -> Result<Shader, String> {
        let mut shader = null_mut();
        let to = &raw mut shader;
        let code = if is_vertex {
            call!(self.functions, create_vertex_shader, tokens.as_ptr(), to)
        } else {
            call!(self.functions, create_pixel_shader, tokens.as_ptr(), to)
        };
        Object::new("Create*Shader", code, shader)
    }

    /// Clear the targets with [`CLEAR`] and draw.
    pub fn draw(&self, draw: &Draw<'_>) -> Result<Answer, String> {
        let result = self.answer(draw);
        result.map_err(|error| format!("LOST {} {error}", self.name))
    }

    fn answer(&self, draw: &Draw<'_>) -> Result<Answer, String> {
        self.clear(draw.inputs)?;
        for (index, target) in (0..).zip(&self.targets) {
            let is_bound = draw.targets & (1 << index) != 0;
            let target = if is_bound { target.raw() } else { null_mut() };
            require(
                "SetRenderTarget",
                call!(self.functions, set_render_target, index, target),
            )?;
        }
        self.set_constants(draw.inputs)?;
        self.with_states(draw, || self.shown(draw))
    }

    /// Do something with the states of a draw, and set those from before again.
    fn with_states<Out>(
        &self,
        draw: &Draw<'_>,
        act: impl FnOnce() -> Result<Out, String>,
    ) -> Result<Out, String> {
        let mut before = null_mut();
        let to = &raw mut before;
        let code = call!(self.functions, create_state_block, D3DSBT_ALL, to);
        let before = Object::<IDirect3DStateBlock9Vtbl>::new("CreateStateBlock", code, before)?;
        for call in draw.calls.iter().copied().flatten() {
            self.set(call)?;
        }
        let result = act();
        require("Apply", call!(before, apply))?;
        result
    }

    /// Draw with the states that are set, and read the targets.
    fn shown(&self, draw: &Draw<'_>) -> Result<Answer, String> {
        if draw.has_depth {
            self.attach_depth()?;
        }
        let textures = self.bind(&draw.images)?;
        self.run(draw)?;
        let pixels = self.targets.iter().enumerate().map(|(index, target)| {
            if draw.targets & (1 << index) == 0 {
                Ok(vec![[CLEAR; 4]; self.side * self.side])
            } else {
                self.read(target, &self.copy)
            }
        });
        let pixels = pixels.collect::<Result<_, _>>().map(Answer);
        for slot in slots() {
            call!(self.functions, set_texture, slot, null_mut());
        }
        drop(textures);
        pixels
    }

    /// Draw with the states and the targets that are set.
    fn run(&self, draw: &Draw<'_>) -> Result<(), String> {
        let made = |is_vertex, tokens: Option<&[u32]>| {
            tokens
                .map(|tokens| self.shader(is_vertex, tokens))
                .transpose()
        };
        let [vertex, pixel] = [made(true, draw.vertex)?, made(false, draw.pixel)?];
        let raw = |shader: &Option<Shader>| shader.as_ref().map_or(null_mut(), Object::raw);
        let mut declaration = null_mut();
        let to = &raw mut declaration;
        let elements = draw.elements.as_ptr().cast();
        let code = call!(self.functions, create_vertex_declaration, elements, to);
        let declaration = Shader::new("CreateVertexDeclaration", code, declaration)?;
        let count = draw.vertices.len() / draw.stride;
        let (kind, count) = if draw.is_points {
            (D3DPT_POINTLIST, count)
        } else {
            (D3DPT_TRIANGLELIST, count / 3)
        };
        let count = u32::try_from(count).expect("few vertices");
        let stride = u32::try_from(draw.stride * 4).expect("a small vertex");
        let data = draw.vertices.as_ptr().cast();
        let device = &self.functions;
        let codes = [
            call!(device, set_vertex_declaration, declaration.raw()),
            call!(device, set_vertex_shader, raw(&vertex)),
            call!(device, set_pixel_shader, raw(&pixel)),
            call!(device, begin_scene),
        ];
        for code in codes {
            require("the draw", code)?;
        }
        if let Some(tile) = draw.tile {
            for (index, vertex) in draw.vertices.chunks(draw.stride).enumerate() {
                self.enter(index, tile)?;
                let data = vertex.as_ptr().cast();
                let code = call!(device, draw_primitive_up, kind, 1, data, stride);
                require("the draw of a point", code)?;
            }
        } else {
            let code = call!(device, draw_primitive_up, kind, count, data, stride);
            require("the draw", code)?;
        }
        let codes = [
            call!(device, end_scene),
            call!(device, set_vertex_shader, null_mut()),
            call!(device, set_pixel_shader, null_mut()),
        ];
        for code in codes {
            require("the end of the draw", code)?;
        }
        Ok(())
    }

    /// Write [`CLEAR`] into every target by a draw, as `Clear` limits a colour to 0 to 1.
    fn clear(&self, inputs: &Inputs) -> Result<(), String> {
        for (index, target) in (0..).zip(&self.targets) {
            let code = call!(self.functions, set_render_target, index, target.raw());
            require("SetRenderTarget", code)?;
        }
        let vertex = Program::vertex(3)
            .declare(DeclUsage::Position, 0, v(0).all())
            .declare(DeclUsage::Position, 0, o(0).all())
            .op(MOV, o(0).all(), &[v(0).read()]);
        let pixel = (0..4).fold(
            Program::pixel(3).define(0, [CLEAR; 4]),
            |program, target| program.op(MOV, oc(target).all(), &[c(0).read()]),
        );
        let position = D3DVERTEXELEMENT9 {
            stream: 0,
            offset: 0,
            type_: D3DDECLTYPE_FLOAT4,
            method: D3DDECLMETHOD_DEFAULT,
            usage: D3DDECLUSAGE_POSITION,
            usage_index: 0,
        };
        // One triangle around the target.
        let corners = [
            [-1.0, -3.0, 0.5, 1.0],
            [-1.0, 3.0, 0.5, 1.0],
            [5.0, 3.0, 0.5, 1.0],
        ];
        self.run(&Draw {
            vertex: Some(&vertex.tokens()),
            pixel: Some(&pixel.tokens()),
            elements: &[position, D3DDECL_END],
            vertices: corners.as_flattened(),
            stride: 4,
            is_points: false,
            tile: None,
            targets: 0xF,
            images: [None; SLOTS],
            inputs,
            calls: &[],
            has_depth: false,
        })
    }

    /// Draw into a tile of the target alone from now on.
    fn enter(&self, index: usize, tile: usize) -> Result<(), String> {
        let across = self.side / tile;
        let [x, y] = [index % across, index / across].map(|at| at * tile);
        let [left, top, side] = [x, y, tile].map(|at| u32::try_from(at).expect("a small target"));
        let viewport = D3DVIEWPORT9 {
            x: left,
            y: top,
            width: side,
            height: side,
            min_z: 0.0,
            max_z: 1.0,
        };
        // Left, top, right and bottom. A point is larger than its viewport.
        let edges = [left, top, left + side, top + side].map(u32::cast_signed);
        let device = &self.functions;
        let codes = [
            call!(device, set_viewport, (&raw const viewport).cast()),
            call!(device, set_scissor_rect, edges.as_ptr().cast()),
            call!(device, set_render_state, D3DRS_SCISSORTESTENABLE, 1),
        ];
        for code in codes {
            require("the viewport of a point", code)?;
        }
        Ok(())
    }

    /// Bind a depth buffer for all later draws.
    fn attach_depth(&self) -> Result<(), String> {
        let side = u32::try_from(self.side).expect("a small target");
        let device = &self.functions;
        let mut depth = null_mut();
        let to = &raw mut depth;
        let none = null_mut();
        let format = D3DFMT_D24S8;
        let code = call!(
            device,
            create_depth_stencil_surface,
            side,
            side,
            format,
            0,
            0,
            0,
            to,
            none
        );
        let depth = Surface::new("CreateDepthStencilSurface", code, depth)?;
        let codes = [
            call!(device, set_depth_stencil_surface, depth.raw()),
            call!(device, set_render_state, D3DRS_ZENABLE, 1),
            call!(device, set_render_state, D3DRS_ZFUNC, D3DCMP_ALWAYS),
        ];
        for code in codes {
            require("the depth buffer", code)?;
        }
        Ok(())
    }

    fn set(&self, call: &Call) -> Result<(), String> {
        let device = &self.functions;
        let codes = match *call {
            Call::Render(state, value) => [call!(device, set_render_state, state, value), 0],
            Call::Stage(stage, kind, value) => {
                let code = call!(device, set_texture_stage_state, stage, kind, value);
                [code, 0]
            }
            Call::Transform(index, ref matrix) => {
                let matrix = (&raw const *matrix).cast();
                [call!(device, set_transform, index, matrix), 0]
            }
            Call::Material(ref material) => {
                let material = (&raw const *material).cast();
                [call!(device, set_material, material), 0]
            }
            Call::Light(index, ref light) => {
                let light = (&raw const *light).cast();
                let code = call!(device, set_light, index, light);
                [code, call!(device, light_enable, index, 1)]
            }
            Call::Plane(index, ref plane) => {
                [call!(device, set_clip_plane, index, plane.as_ptr()), 0]
            }
        };
        for code in codes {
            require("a state", code)?;
        }
        Ok(())
    }

    fn set_constants(&self, inputs: &Inputs) -> Result<(), String> {
        const PIXEL_FLOATS: u32 = 224;
        let device = &self.functions;
        // The rows behind the ones of the scene are open in the interpreter.
        let floats =
            (0..self.rows.cast_signed()).map(|index| inputs.constant(index).unwrap_or_default());
        let floats: Vec<_> = floats.collect();
        let floats = floats.as_flattened().as_ptr();
        let ints = inputs.ints.as_flattened().as_ptr();
        let bools: [i32; SLOTS] =
            std::array::from_fn(|index| i32::from(inputs.bools & (1 << index) != 0));
        let bools = bools.as_ptr();
        let codes = [
            call!(device, set_vertex_shader_constant_f, 0, floats, self.rows),
            call!(device, set_vertex_shader_constant_i, 0, ints, 16),
            call!(device, set_vertex_shader_constant_b, 0, bools, 16),
            call!(device, set_pixel_shader_constant_f, 0, floats, PIXEL_FLOATS),
            call!(device, set_pixel_shader_constant_i, 0, ints, 16),
            call!(device, set_pixel_shader_constant_b, 0, bools, 16),
        ];
        for code in codes {
            require("the constants", code)?;
        }
        let states = [
            D3DTSS_BUMPENVMAT00,
            D3DTSS_BUMPENVMAT01,
            D3DTSS_BUMPENVMAT10,
            D3DTSS_BUMPENVMAT11,
            D3DTSS_BUMPENVLSCALE,
            D3DTSS_BUMPENVLOFFSET,
        ];
        for (stage, rows) in (0..).zip(inputs.bump.chunks(2)) {
            for (state, value) in states.into_iter().zip(rows.as_flattened()) {
                let value = value.to_bits();
                let code = call!(device, set_texture_stage_state, stage, state, value);
                require("SetTextureStageState", code)?;
            }
        }
        Ok(())
    }

    /// Bind the textures of the slots; they are released after the draw.
    ///
    /// Vertex shaders in software take only textures of another pool, so there
    /// the vertex slots stay empty.
    fn bind(&self, images: &[Option<Image>; SLOTS]) -> Result<Vec<(Image, Shader)>, String> {
        let mut textures: Vec<(Image, Shader)> = Vec::new();
        let is_software = self.rows > MAX_VERTEX_SHADER_CONST;
        for (slot, &image) in slots().zip(images.iter().chain(images)) {
            let is_empty = is_software && slot >= D3DVERTEXTEXTURESAMPLER0;
            let Some(image) = image.filter(|_| !is_empty) else {
                continue;
            };
            let at = textures.iter().position(|(other, _)| *other == image);
            let at = if let Some(at) = at {
                at
            } else {
                textures.push((image, self.texture(image)?));
                textures.len() - 1
            };
            let texture = textures[at].1.raw();
            require(
                "SetTexture",
                call!(self.functions, set_texture, slot, texture),
            )?;
        }
        Ok(textures)
    }

    fn texture(&self, image: Image) -> Result<Shader, String> {
        let [width, height, depth] = image.size().map(|side| u32::try_from(side).expect("small"));
        let levels = u32::try_from(Image::LEVELS).expect("a few levels");
        let (format, pool) = (D3DFMT_A32B32G32R32F, D3DPOOL_MANAGED);
        let device = &self.functions;
        let mut texture = null_mut();
        let to = &raw mut texture;
        let none = null_mut();
        let code = match image {
            Image::Cube => call!(
                device,
                create_cube_texture,
                width,
                levels,
                0,
                format,
                pool,
                to,
                none
            ),
            Image::Volume => call!(
                device,
                create_volume_texture,
                width,
                height,
                depth,
                levels,
                0,
                format,
                pool,
                to,
                none
            ),
            _ => call!(
                device,
                create_texture,
                width,
                height,
                levels,
                0,
                format,
                pool,
                to,
                none
            ),
        };
        let texture = Shader::new("Create*Texture", code, texture)?;
        for mip in image.mips() {
            let level = u32::try_from(mip.level).expect("a level");
            let face = u32::try_from(mip.slice).expect("a face");
            let row = mip.size[0] * PIXEL_BYTES;
            let slice = row * mip.size[1];
            let mut rect = D3DLOCKED_RECT {
                pitch: 0,
                bits: null_mut(),
            };
            let mut volume = D3DLOCKED_BOX {
                row_pitch: 0,
                slice_pitch: 0,
                bits: null_mut(),
            };
            let code = match image {
                Image::Cube => call!(
                    texture.known_as::<IDirect3DCubeTexture9Vtbl>(),
                    lock_rect,
                    face,
                    level,
                    &raw mut rect,
                    null(),
                    0
                ),
                Image::Volume => call!(
                    texture.known_as::<IDirect3DVolumeTexture9Vtbl>(),
                    lock_box,
                    level,
                    &raw mut volume,
                    null(),
                    0
                ),
                _ => call!(
                    texture.known_as::<IDirect3DTexture9Vtbl>(),
                    lock_rect,
                    level,
                    &raw mut rect,
                    null(),
                    0
                ),
            };
            require("Lock", code)?;
            let (bits, pitches) = if image == Image::Volume {
                (volume.bits, [volume.row_pitch, volume.slice_pitch])
            } else {
                (rect.bits, [rect.pitch, 0])
            };
            let pitches = pitches.map(|pitch| usize::try_from(pitch).expect("a pitch"));
            for (number, texels) in mip.bytes.chunks(row).enumerate() {
                let lines = slice / row;
                let offset = number / lines * pitches[1] + number % lines * pitches[0];
                // SAFETY: the locked level has this row of this slice.
                let to = unsafe { bits.cast::<u8>().add(offset) };
                // SAFETY: the row is as long as the texels, and mapped until the unlock.
                unsafe { to.copy_from_nonoverlapping(texels.as_ptr(), texels.len()) };
            }
            let code = match image {
                Image::Cube => call!(
                    texture.known_as::<IDirect3DCubeTexture9Vtbl>(),
                    unlock_rect,
                    face,
                    level
                ),
                Image::Volume => call!(
                    texture.known_as::<IDirect3DVolumeTexture9Vtbl>(),
                    unlock_box,
                    level
                ),
                _ => call!(
                    texture.known_as::<IDirect3DTexture9Vtbl>(),
                    unlock_rect,
                    level
                ),
            };
            require("Unlock", code)?;
        }
        Ok(texture)
    }

    /// Draw into a target with four samples and give the averages of their pixels.
    ///
    /// The target has eight bits per lane: the reference rasterizer has no
    /// other with several samples.
    pub fn draw_multisampled(&self, draw: &Draw<'_>) -> Result<Vec<[u8; 4]>, String> {
        let side = u32::try_from(self.side).expect("a small target");
        let (device, format) = (&self.functions, D3DFMT_A8R8G8B8);
        let samples = D3DMULTISAMPLE_4_SAMPLES;
        let mut target = null_mut();
        let to = &raw mut target;
        let none = null_mut();
        let code = call!(
            device,
            create_render_target,
            side,
            side,
            format,
            samples,
            0,
            0,
            to,
            none
        );
        let target = Surface::new("CreateRenderTarget", code, target)?;
        let average = surface(device, format, D3DUSAGE_RENDERTARGET, D3DPOOL_DEFAULT, side)?;
        let copy = surface(device, format, 0, D3DPOOL_SYSTEMMEM, side)?;
        let colors = u32::try_from(COLORS).expect("a few targets");
        for index in 0..colors {
            let target = if index == 0 { target.raw() } else { null_mut() };
            let code = call!(device, set_render_target, index, target);
            require("SetRenderTarget", code)?;
        }
        let code = call!(device, clear, 0, null(), D3DCLEAR_TARGET, 0, 1.0, 0);
        require("Clear", code)?;
        self.with_states(draw, || self.run(draw))?;
        let (from, to) = (target.raw(), average.raw());
        let code = call!(device, stretch_rect, from, null(), to, null(), D3DTEXF_NONE);
        require("StretchRect", code)?;
        self.read(&average, &copy)
    }

    /// The pixels of a target, by a copy in the memory of the system with the same format.
    fn read<Pixel: Copy>(&self, target: &Surface, copy: &Surface) -> Result<Vec<Pixel>, String> {
        let code = call!(
            self.functions,
            get_render_target_data,
            target.raw(),
            copy.raw()
        );
        require("GetRenderTargetData", code)?;
        let mut rect = D3DLOCKED_RECT {
            pitch: 0,
            bits: null_mut(),
        };
        let code = call!(copy, lock_rect, &raw mut rect, null(), D3DLOCK_READONLY);
        require("LockRect", code)?;
        let pitch = usize::try_from(rect.pitch).expect("a pitch");
        let pixels = (0..self.side * self.side).map(|at| {
            let offset = at / self.side * pitch + at % self.side * size_of::<Pixel>();
            // SAFETY: the locked surface has this pixel.
            let pixel = unsafe { rect.bits.cast_const().byte_add(offset) };
            // SAFETY: the callers read a pixel as the numbers of its format,
            // and it is mapped until the unlock.
            unsafe { pixel.cast::<Pixel>().read_unaligned() }
        });
        let pixels = pixels.collect();
        require("UnlockRect", call!(copy, unlock_rect))?;
        Ok(pixels)
    }
}

/// The slots of the pixel stage, then those of the vertex stage.
fn slots() -> impl Iterator<Item = u32> {
    let pixel = 0..u32::try_from(SLOTS).expect("a few slots");
    let vertex = u32::try_from(VERTEX_SLOTS).expect("a few slots");
    pixel.chain((0..vertex).map(|slot| D3DVERTEXTEXTURESAMPLER0 + slot))
}

/// What the validator of the runtime says about a shader.
///
/// `Create*Shader` gives a code alone. Empty where the runtime has no
/// validator.
fn refusals(tokens: &[u32]) -> Vec<String> {
    let mut messages: Vec<String> = Vec::new();
    let Some(create) = exported(c"Direct3DShaderValidatorCreate9") else {
        return messages;
    };
    // SAFETY: the export has this signature.
    let create = unsafe {
        std::mem::transmute::<*mut c_void, unsafe extern "system" fn() -> *mut c_void>(
            create.as_ptr(),
        )
    };
    // SAFETY: the call takes nothing.
    let validator = unsafe { create() };
    let Ok(validator) = Object::<IDirect3DShaderValidator9Vtbl>::new("", 0, validator) else {
        return messages;
    };
    let hear: Listener = hear;
    let hear = hear as *mut c_void;
    let context = (&raw mut messages).cast();
    call!(validator, begin, hear, context, 0);
    let file = c"".as_ptr().cast();
    for (line, range) in (0..).zip(instructions(tokens)) {
        let count = u32::try_from(range.len()).expect("a short instruction");
        let start = tokens[range].as_ptr();
        call!(validator, instruction, file, line, start, count);
    }
    call!(validator, end);
    drop(validator);
    messages
}

/// The version token, each instruction and the end token.
pub fn instructions(tokens: &[u32]) -> Vec<Range<usize>> {
    const OPERAND: u32 = 1 << 31;
    const DEF: u32 = 81;
    const END: u32 = 0xFFFF;
    let is_model_1 = (tokens[0] >> 8) & 0xFF == 1;
    let mut ranges = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let length = match tokens[at] {
            _ if at == 0 => 1,
            END => 1,
            DEF if is_model_1 => 6,
            _ if is_model_1 => {
                let operands = tokens[at + 1..].iter();
                1 + operands.take_while(|&token| token & OPERAND != 0).count()
            }
            token => 1 + usize::try_from((token >> 24) & 0xF).expect("a length"),
        };
        ranges.push(at..at + length);
        at += length;
    }
    ranges
}

/// The function the validator calls for a message.
type Listener =
    unsafe extern "system" fn(*const c_char, i32, usize, usize, *const c_char, *mut c_void) -> i32;

/// Keep a message of the validator.
///
/// # Safety
/// `context` is the list [`refusals`] gave to `begin`, and `message` null or a
/// text that ends with a zero.
unsafe extern "system" fn hear(
    _: *const c_char,
    line: i32,
    _: usize,
    _: usize,
    message: *const c_char,
    context: *mut c_void,
) -> i32 {
    // SAFETY: by the contract, and nothing else uses the list during the call.
    let messages = unsafe { &mut *context.cast::<Vec<String>>() };
    if !message.is_null() {
        // SAFETY: by the contract.
        let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        messages.push(format!("instruction {line}: {text}"));
    }
    0
}
