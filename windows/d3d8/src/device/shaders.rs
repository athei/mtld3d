//! Vertex and pixel shaders, which D3D8 names by `DWORD` handle.
//!
//! A D3D8 vertex shader is a declaration, binding stream data to input
//! registers, with an optional vs.1.x program; D3D9 splits it into a vertex
//! declaration and a program that declares its own inputs. Each handle keeps
//! both D3D9 objects and the tokens the application gave, which
//! `GetVertexShaderDeclaration` and `GetVertexShaderFunction` hand back. A
//! handle that is not a shader's is an FVF code, which D3D9 sets with
//! `SetFVF`.

use core::ffi::c_void;

use mtld3d_core::d3d8::{
    DeclConstants, ShadowSlot, declaration9, is_vertex_shader_handle, undeclared_inputs, validates,
    vertex_program9,
};
use mtld3d_shared::ValueIn;
use mtld3d_types::{D3D_OK, D3DERR_INVALIDCALL, IDirect3DDevice9Vtbl};

use super::{device_api_lock, inner, with_state};
use crate::{
    LOG_TARGET, PS_VERSION_BASE, VS_VERSION_BASE,
    com::{release9, write_u32},
    read_declaration, read_program,
};

/// A D3D8 vertex shader: its D3D9 declaration and program, and the tokens it was made from.
pub struct VertexShader8 {
    declaration: Vec<u32>,
    function: Option<Vec<u32>>,
    constants: Vec<DeclConstants>,
    decl9: *mut c_void,
    /// Null for a declaration with no program, drawn by the fixed-function pipeline.
    shader9: *mut c_void,
}

impl VertexShader8 {
    /// The D3D9 objects the shader holds a reference on.
    pub fn objects(self) -> impl Iterator<Item = *mut c_void> {
        [self.decl9, self.shader9]
            .into_iter()
            .filter(|o| !o.is_null())
    }
}

/// A D3D8 pixel shader: its D3D9 one, and the program it was made from.
pub struct PixelShader8 {
    function: Vec<u32>,
    pub shader9: *mut c_void,
}

/// Copy `tokens` out to an application's buffer.
///
/// The `Get...Function` calls and `GetVertexShaderDeclaration` do this.
///
/// A null `data` asks only for the size. A buffer too small is refused with
/// `INVALIDCALL` and the size left as the application gave it, as D3D8 does.
fn copy_tokens_out(tokens: &[u32], data: *mut c_void, size: *mut u32) -> i32 {
    // SAFETY: per the D3D8 ABI `size` is null or a readable `DWORD`; no alignment is assumed.
    let Some(given) = (unsafe { ValueIn::<u32>::read_opt(size.cast()) }) else {
        return D3DERR_INVALIDCALL;
    };
    let bytes = u32::try_from(size_of_val(tokens)).unwrap_or(u32::MAX);
    if !data.is_null() {
        if given < bytes {
            return D3DERR_INVALIDCALL;
        }
        // SAFETY: `data` holds at least `bytes` bytes (checked against the
        // size the application gave), it does not overlap the shader's own
        // copy, and a byte copy assumes no alignment.
        unsafe {
            core::ptr::copy_nonoverlapping(
                tokens.as_ptr().cast::<u8>(),
                data.cast::<u8>(),
                size_of_val(tokens),
            );
        }
    }
    write_u32(size, bytes);
    D3D_OK
}

pub extern "system" fn create_vertex_shader(
    this: *mut c_void,
    declaration: *const u32,
    function: *const u32,
    out: *mut u32,
    _usage: u32,
) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let Some(declaration) = read_declaration(declaration) else {
        return D3DERR_INVALIDCALL;
    };
    let translated = match declaration9(&declaration) {
        Ok(translated) => translated,
        Err(err) => {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET, "CreateVertexShader: declaration not taken ({err:?}) → INVALIDCALL");
            return D3DERR_INVALIDCALL;
        }
    };
    if function.is_null() && !translated.fixed_function_draws() {
        mtld3d_shared::log_once_warn!(target: LOG_TARGET, "CreateVertexShader: the fixed-function pipeline takes only a three-float normal → INVALIDCALL");
        return D3DERR_INVALIDCALL;
    }
    let function = if function.is_null() {
        None
    } else {
        match read_program(function) {
            Some(program) if validates(&program, VS_VERSION_BASE) => Some(program),
            _ => return D3DERR_INVALIDCALL,
        }
    };
    if let Some(program) = &function {
        let missing = undeclared_inputs(program, &translated.registers);
        if missing != 0 {
            mtld3d_shared::log_once_warn!(target: LOG_TARGET, "CreateVertexShader: the program reads inputs the declaration does not supply (mask {missing:#x}) → INVALIDCALL");
            return D3DERR_INVALIDCALL;
        }
    }
    let mut decl9: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_vertex_declaration,
        translated.elements.as_ptr().cast(),
        &raw mut decl9
    );
    if hr != D3D_OK {
        return hr;
    }
    let mut shader9: *mut c_void = core::ptr::null_mut();
    if let Some(program) = &function {
        let program9 = vertex_program9(program, &translated.registers);
        let hr = dev!(
            this,
            create_vertex_shader,
            program9.as_ptr(),
            &raw mut shader9
        );
        if hr != D3D_OK {
            release9(decl9);
            return hr;
        }
    }
    let shader = VertexShader8 {
        declaration,
        function,
        constants: translated.constants,
        decl9,
        shader9,
    };
    let handle = with_state(this, |s| {
        s.hidden += if shader9.is_null() { 1 } else { 2 };
        s.vertex_shaders.insert(shader)
    });
    write_u32(out, handle);
    D3D_OK
}

/// `SetVertexShader`: a handle sets that shader; anything else is an FVF code.
///
/// A shader handle sets its declaration, program and constants.
pub extern "system" fn set_vertex_shader(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    if !is_vertex_shader_handle(handle) {
        let hr = dev!(this, set_vertex_shader, core::ptr::null_mut());
        if hr != D3D_OK {
            return hr;
        }
        let hr = dev!(this, set_fvf, handle);
        if hr == D3D_OK {
            with_state(this, |s| s.set_shadow(&ShadowSlot::VertexShader, handle));
        }
        return hr;
    }
    with_state(this, |s| {
        let Some(shader) = s.vertex_shaders.get(handle) else {
            return D3DERR_INVALIDCALL;
        };
        let hr = dev!(this, set_vertex_declaration, shader.decl9);
        if hr != D3D_OK {
            return hr;
        }
        let hr = dev!(this, set_vertex_shader, shader.shader9);
        if hr != D3D_OK {
            return hr;
        }
        for constants in &shader.constants {
            let count = u32::try_from(constants.values.len() / 4).unwrap_or(u32::MAX);
            dev!(
                this,
                set_vertex_shader_constant_f,
                constants.register,
                constants.values.as_ptr().cast(),
                count
            );
        }
        s.set_shadow(&ShadowSlot::VertexShader, handle);
        D3D_OK
    })
}

pub extern "system" fn get_vertex_shader(this: *mut c_void, out: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    write_u32(
        out,
        with_state(this, |s| s.shadow.get(&ShadowSlot::VertexShader)),
    );
    D3D_OK
}

/// `DeleteVertexShader`: a shader still set is unset first, leaving FVF 0, as D3D8 does.
pub extern "system" fn delete_vertex_shader(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    if !is_vertex_shader_handle(handle) {
        return D3DERR_INVALIDCALL;
    }
    if with_state(this, |s| s.shadow.get(&ShadowSlot::VertexShader)) == handle {
        set_vertex_shader(this, 0);
    }
    let Some(shader) = with_state(this, |s| s.vertex_shaders.remove(handle)) else {
        return D3DERR_INVALIDCALL;
    };
    // Before the releases: each reports back to `device_child_released`, which reads the count.
    let released = if shader.shader9.is_null() { 1 } else { 2 };
    with_state(this, |s| s.hidden -= released);
    for object in shader.objects() {
        release9(object);
    }
    D3D_OK
}

pub extern "system" fn set_vertex_shader_constant(
    this: *mut c_void,
    register: u32,
    data: *const c_void,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(
        this,
        set_vertex_shader_constant_f,
        register,
        data.cast(),
        count
    )
}

pub extern "system" fn get_vertex_shader_constant(
    this: *mut c_void,
    register: u32,
    data: *mut c_void,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(
        this,
        get_vertex_shader_constant_f,
        register,
        data.cast(),
        count
    )
}

pub extern "system" fn get_vertex_shader_declaration(
    this: *mut c_void,
    handle: u32,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    with_state(this, |s| {
        s.vertex_shaders
            .get(handle)
            .map_or(D3DERR_INVALIDCALL, |shader| {
                copy_tokens_out(&shader.declaration, data, size)
            })
    })
}

pub extern "system" fn get_vertex_shader_function(
    this: *mut c_void,
    handle: u32,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    with_state(this, |s| {
        s.vertex_shaders
            .get(handle)
            .map_or(D3DERR_INVALIDCALL, |shader| {
                copy_tokens_out(shader.function.as_deref().unwrap_or_default(), data, size)
            })
    })
}

pub extern "system" fn create_pixel_shader(
    this: *mut c_void,
    function: *const u32,
    out: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let function = match read_program(function) {
        Some(program) if validates(&program, PS_VERSION_BASE) => program,
        _ => return D3DERR_INVALIDCALL,
    };
    let mut shader9: *mut c_void = core::ptr::null_mut();
    let hr = dev!(
        this,
        create_pixel_shader,
        function.as_ptr(),
        &raw mut shader9
    );
    if hr != D3D_OK {
        return hr;
    }
    let handle = with_state(this, |s| {
        s.hidden += 1;
        s.pixel_shaders.insert(PixelShader8 { function, shader9 })
    });
    write_u32(out, handle);
    D3D_OK
}

/// `SetPixelShader`: handle 0 is the fixed-function pipeline.
pub extern "system" fn set_pixel_shader(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    with_state(this, |s| {
        let shader9 = if handle == 0 {
            core::ptr::null_mut()
        } else {
            match s.pixel_shaders.get(handle) {
                Some(shader) => shader.shader9,
                None => return D3DERR_INVALIDCALL,
            }
        };
        let hr = dev!(this, set_pixel_shader, shader9);
        if hr == D3D_OK {
            s.set_shadow(&ShadowSlot::PixelShader, handle);
        }
        hr
    })
}

pub extern "system" fn get_pixel_shader(this: *mut c_void, out: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    write_u32(
        out,
        with_state(this, |s| s.shadow.get(&ShadowSlot::PixelShader)),
    );
    D3D_OK
}

/// `DeletePixelShader`: a shader still set is unset first, as D3D8 does.
pub extern "system" fn delete_pixel_shader(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    if handle != 0 && with_state(this, |s| s.shadow.get(&ShadowSlot::PixelShader)) == handle {
        set_pixel_shader(this, 0);
    }
    let Some(shader) = with_state(this, |s| s.pixel_shaders.remove(handle)) else {
        return D3DERR_INVALIDCALL;
    };
    // Before the release, as in `delete_vertex_shader`.
    with_state(this, |s| s.hidden -= 1);
    release9(shader.shader9);
    D3D_OK
}

pub extern "system" fn set_pixel_shader_constant(
    this: *mut c_void,
    register: u32,
    data: *const c_void,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(
        this,
        set_pixel_shader_constant_f,
        register,
        data.cast(),
        count
    )
}

pub extern "system" fn get_pixel_shader_constant(
    this: *mut c_void,
    register: u32,
    data: *mut c_void,
    count: u32,
) -> i32 {
    let _api = device_api_lock(this);
    dev!(
        this,
        get_pixel_shader_constant_f,
        register,
        data.cast(),
        count
    )
}

pub extern "system" fn get_pixel_shader_function(
    this: *mut c_void,
    handle: u32,
    data: *mut c_void,
    size: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    with_state(this, |s| {
        s.pixel_shaders
            .get(handle)
            .map_or(D3DERR_INVALIDCALL, |shader| {
                copy_tokens_out(&shader.function, data, size)
            })
    })
}
