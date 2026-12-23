//! Render states, texture stage states and state blocks: where D3D8's state and D3D9's differ.
//!
//! D3D8 render states D3D9 dropped are kept here; `ZBIAS` becomes
//! `DEPTHBIAS` and the software vertex processing state a method. The stage
//! states D3D9 moved to samplers go to the sampler of the same number. State
//! blocks are D3D9's, named by handle, each with the D3D8-only state it holds
//! ([`ShadowBlock`]).

use core::ffi::c_void;

use mtld3d_core::d3d8::{
    RenderState8, ShadowBlock, kept_slot, render_state, sampler_state, sampler_value,
    zbias_depth_bias,
};
use mtld3d_types::{
    D3D_OK, D3DERR_INVALIDCALL, D3DRS_DEPTHBIAS, IDirect3DDevice9Vtbl, IDirect3DStateBlock9Vtbl,
};

use super::{device_api_lock, inner, with_state};
use crate::com::{release9, write_u32};

/// A D3D8 state block: a D3D9 one, and the D3D8-only state it holds.
pub struct StateBlock8 {
    pub block9: *mut c_void,
    shadow: ShadowBlock,
}

pub extern "system" fn set_render_state(this: *mut c_void, state: u32, value: u32) -> i32 {
    let _api = device_api_lock(this);
    match render_state(state) {
        RenderState8::Shared => dev!(this, set_render_state, state, value),
        RenderState8::Kept => {
            if let Some(slot) = kept_slot(state) {
                with_state(this, |s| s.set_shadow(&slot, value));
            }
            D3D_OK
        }
        RenderState8::ZBias => {
            let hr = dev!(
                this,
                set_render_state,
                D3DRS_DEPTHBIAS,
                zbias_depth_bias(value)
            );
            if hr == D3D_OK
                && let Some(slot) = kept_slot(state)
            {
                with_state(this, |s| s.set_shadow(&slot, value));
            }
            hr
        }
        RenderState8::SoftwareVertexProcessing => {
            dev!(this, set_software_vertex_processing, i32::from(value != 0))
        }
    }
}

pub extern "system" fn get_render_state(this: *mut c_void, state: u32, out: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    match render_state(state) {
        RenderState8::Shared => dev!(this, get_render_state, state, out),
        RenderState8::Kept | RenderState8::ZBias => {
            let value =
                kept_slot(state).map_or(0, |slot| with_state(this, |s| s.shadow.get(&slot)));
            write_u32(out, value);
            D3D_OK
        }
        RenderState8::SoftwareVertexProcessing => {
            let on = dev!(this, get_software_vertex_processing);
            write_u32(out, u32::from(on != 0));
            D3D_OK
        }
    }
}

pub extern "system" fn set_texture_stage_state(
    this: *mut c_void,
    stage: u32,
    kind: u32,
    value: u32,
) -> i32 {
    let _api = device_api_lock(this);
    sampler_state(kind).map_or_else(
        || dev!(this, set_texture_stage_state, stage, kind, value),
        |sampler| {
            dev!(
                this,
                set_sampler_state,
                stage,
                sampler,
                sampler_value(sampler, value)
            )
        },
    )
}

pub extern "system" fn get_texture_stage_state(
    this: *mut c_void,
    stage: u32,
    kind: u32,
    out: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    sampler_state(kind).map_or_else(
        || dev!(this, get_texture_stage_state, stage, kind, out),
        |sampler| dev!(this, get_sampler_state, stage, sampler, out),
    )
}

/// Store a D3D9 state block and write its new handle.
fn insert_block(this: *mut c_void, block9: *mut c_void, shadow: ShadowBlock, out: *mut u32) {
    let handle = with_state(this, |s| {
        s.hidden += 1;
        s.blocks.insert(StateBlock8 { block9, shadow })
    });
    write_u32(out, handle);
}

pub extern "system" fn create_state_block(
    this: *mut c_void,
    block_type: u32,
    out: *mut u32,
) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let mut block9: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, create_state_block, block_type, &raw mut block9);
    if hr == D3D_OK && !block9.is_null() {
        let shadow = with_state(this, |s| ShadowBlock::of_type(block_type, &s.shadow));
        insert_block(this, block9, shadow, out);
    }
    hr
}

pub extern "system" fn begin_state_block(this: *mut c_void) -> i32 {
    let _api = device_api_lock(this);
    let hr = dev!(this, begin_state_block);
    if hr == D3D_OK {
        with_state(this, |s| s.recording = Some(ShadowBlock::recording()));
    }
    hr
}

pub extern "system" fn end_state_block(this: *mut c_void, out: *mut u32) -> i32 {
    let _api = device_api_lock(this);
    if out.is_null() {
        return D3DERR_INVALIDCALL;
    }
    let mut block9: *mut c_void = core::ptr::null_mut();
    let hr = dev!(this, end_state_block, &raw mut block9);
    let shadow = with_state(this, |s| s.recording.take());
    if hr == D3D_OK && !block9.is_null() {
        insert_block(
            this,
            block9,
            shadow.unwrap_or_else(ShadowBlock::recording),
            out,
        );
    }
    hr
}

/// `ApplyStateBlock`: handle 0, which names no block, applies nothing and succeeds, as in D3D8.
pub extern "system" fn apply_state_block(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    if handle == 0 {
        return D3D_OK;
    }
    with_state(this, |s| {
        let Some(block) = s.blocks.get(handle) else {
            return D3DERR_INVALIDCALL;
        };
        let hr = d9!(IDirect3DStateBlock9Vtbl, block.block9, apply);
        if hr == D3D_OK {
            block.shadow.apply(&mut s.shadow);
        }
        hr
    })
}

pub extern "system" fn capture_state_block(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    with_state(this, |s| {
        let Some(block) = s.blocks.get_mut(handle) else {
            return D3DERR_INVALIDCALL;
        };
        let hr = d9!(IDirect3DStateBlock9Vtbl, block.block9, capture);
        if hr == D3D_OK {
            block.shadow.capture(&s.shadow);
        }
        hr
    })
}

pub extern "system" fn delete_state_block(this: *mut c_void, handle: u32) -> i32 {
    let _api = device_api_lock(this);
    let Some(block) = with_state(this, |s| s.blocks.remove(handle)) else {
        return D3DERR_INVALIDCALL;
    };
    // Before the release, which reports back to `device_child_released`.
    with_state(this, |s| s.hidden -= 1);
    release9(block.block9);
    D3D_OK
}
