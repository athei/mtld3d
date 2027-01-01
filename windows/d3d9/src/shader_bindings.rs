//! Vertex/pixel shader bindings and constant buffers owned by `DeviceInner`.
//!
//! Shader pointer slots own one refcount each via [`CachedComPtr`];
//! `replace_*` setters transfer one refcount into the slot and release
//! the prior slot value via auto-`Drop` on assignment.

use mtld3d_core::shader_constants::{
    rows_differ, store_window, write_float_rows_from, write_window,
};

use super::{
    com_ref::{Bound, CachedComPtr},
    pixel_shader::Direct3DPixelShader9,
    vertex_shader::Direct3DVertexShader9,
};

/// Float constant registers (`c0..c255`), each a `float4`.
///
/// Doubles as a hardware device's `SetVertexShaderConstantF` register-window
/// ceiling: a vertex write whose `[start, start + count)` exceeds the
/// device's file ([`ShaderBindings::vs_float_rows`]) returns
/// `D3DERR_INVALIDCALL` rather than clamping silently into the mirror.
pub const CONSTANT_ROWS: usize = 256;
/// `ps_3_0` `SetPixelShaderConstantF` register-window ceiling.
///
/// The pixel pipeline exposes fewer float constants than the vertex one
/// (224 vs 256), so a pixel write past row 223 is `D3DERR_INVALIDCALL`.
/// Fits within the shared [`CONSTANT_ROWS`] mirror.
pub const PS_FLOAT_CONSTANT_LIMIT: usize = mtld3d_types::MAX_PIXEL_SHADER_CONST as usize;
/// Integer constant registers (`i0..i15`), each an `int4`.
///
/// The SM2/SM3 ceiling — D3DCAPS9 has no per-device override for this
/// count.
pub const INT_CONSTANT_ROWS: usize = 16;
/// Boolean constant registers (`b0..b15`), each a single D3D9 `BOOL`.
///
/// Stored as `i32`, matching the `Set*ShaderConstantB(const BOOL*)` ABI.
pub const BOOL_CONSTANT_COUNT: usize = 16;

pub struct ShaderBindings {
    /// Currently bound vertex shader slot.
    ///
    /// Uses the `Bound` ownership marker — swaps bump the wrapper's
    /// `private_refcount` inline.
    vertex_shader: CachedComPtr<Direct3DVertexShader9, Bound>,
    /// Currently bound pixel shader slot. Same `Bound` semantics.
    pixel_shader: CachedComPtr<Direct3DPixelShader9, Bound>,
    vs_constants: [[f32; 4]; CONSTANT_ROWS],
    /// Vertex float registers `c256` onward, on a software or mixed device only.
    ///
    /// Empty on a hardware device, so its file stays the inline 256 rows and
    /// its setters run the same path; a software device's `c256..c8191` live
    /// here, allocated once at creation.
    vs_constants_software: Box<[[f32; 4]]>,
    ps_constants: [[f32; 4]; CONSTANT_ROWS],
    vs_constants_i: [[i32; 4]; INT_CONSTANT_ROWS],
    vs_constants_b: [i32; BOOL_CONSTANT_COUNT],
    ps_constants_i: [[i32; 4]; INT_CONSTANT_ROWS],
    ps_constants_b: [i32; BOOL_CONSTANT_COUNT],
}

impl ShaderBindings {
    /// Bindings for a device whose vertex float constant file has `vertex_float_rows` rows.
    ///
    /// # Panics
    /// Panics if `vertex_float_rows` is below the 256 rows every device has.
    pub fn new(vertex_float_rows: usize) -> Self {
        let software_rows = vertex_float_rows
            .checked_sub(CONSTANT_ROWS)
            .expect("a vertex float constant file holds at least c0..c255");
        Self {
            vertex_shader: CachedComPtr::null(),
            pixel_shader: CachedComPtr::null(),
            vs_constants: [[0.0; 4]; CONSTANT_ROWS],
            vs_constants_software: vec![[0.0; 4]; software_rows].into_boxed_slice(),
            ps_constants: [[0.0; 4]; CONSTANT_ROWS],
            vs_constants_i: [[0; 4]; INT_CONSTANT_ROWS],
            vs_constants_b: [0; BOOL_CONSTANT_COUNT],
            ps_constants_i: [[0; 4]; INT_CONSTANT_ROWS],
            ps_constants_b: [0; BOOL_CONSTANT_COUNT],
        }
    }

    pub const fn vertex_shader(&self) -> *mut Direct3DVertexShader9 {
        self.vertex_shader.raw()
    }

    pub const fn pixel_shader(&self) -> *mut Direct3DPixelShader9 {
        self.pixel_shader.raw()
    }

    /// Bind `new` as the current vertex shader, transferring one refcount to the slot.
    ///
    /// The transfer runs via [`CachedComPtr::adopt`], releasing the prior
    /// slot value via auto-`Drop` on assignment.
    ///
    /// Returns whether the bound pointer changed. A bound shader is kept
    /// alive by its slot refcount, so identical pointers mean the same
    /// immutable object (same id / input semantics / `max_const_used`) —
    /// callers gate the VDECL / VS-source re-resolve on this.
    pub fn replace_vertex_shader(&mut self, new: *mut Direct3DVertexShader9) -> bool {
        let changed = self.vertex_shader.raw() != new;
        // SAFETY: `new` is null or a live IDirect3DVertexShader9 supplied
        // by the calling D3D9 vtable thunk; AddRef/Release thunks valid
        // for our lifetime.
        self.vertex_shader = unsafe { CachedComPtr::adopt(new) };
        changed
    }

    /// Bind `new` as the current pixel shader, transferring one refcount to the slot.
    ///
    /// The transfer runs via [`CachedComPtr::adopt`], releasing the prior
    /// slot value via auto-`Drop` on assignment.
    ///
    /// Returns whether the bound pointer changed — same soundness as
    /// [`Self::replace_vertex_shader`]: an equal pointer is the same
    /// immutable shader, so callers gate the PS-source re-resolve on it.
    pub fn replace_pixel_shader(&mut self, new: *mut Direct3DPixelShader9) -> bool {
        let changed = self.pixel_shader.raw() != new;
        // SAFETY: see [`Self::replace_vertex_shader`].
        self.pixel_shader = unsafe { CachedComPtr::adopt(new) };
        changed
    }

    /// Write `data` into the VS constant mirror starting at row `start`.
    ///
    /// Returns whether any row actually changed.
    ///
    /// Redundant-set elimination: a same-value constant write produces a
    /// byte-identical mirror (and so a byte-identical encoder delta), so
    /// callers gate encoder propagation on the returned bool.
    /// The comparison preserves exact float bits, including
    /// NaN payloads and signed zero.
    ///
    /// Rows past `c255` land in the software file, and are dropped on a
    /// device that has none, as the API setter's window check already
    /// refused them there.
    pub fn write_vs_constants(&mut self, start: u32, data: &[[f32; 4]]) -> bool {
        let start = start as usize;
        let window_end = start + data.len();
        let end = window_end.min(CONSTANT_ROWS);
        let mut changed = false;
        if start < end {
            let dst = &mut self.vs_constants[start..end];
            let src = &data[..end - start];
            changed = rows_differ(dst, src);
            if changed {
                store_window(dst, src);
            }
        }
        if window_end > CONSTANT_ROWS {
            changed |=
                write_float_rows_from(&mut self.vs_constants_software, CONSTANT_ROWS, start, data);
        }
        changed
    }

    /// Rows of this device's vertex float constant file: 256, or 8192 on a software or mixed one.
    pub fn vs_float_rows(&self) -> usize {
        CONSTANT_ROWS + self.vs_constants_software.len()
    }

    /// The vertex float registers past `c255`; empty on a hardware device.
    pub fn vs_constants_software(&self) -> &[[f32; 4]] {
        &self.vs_constants_software
    }

    /// Write `data` into the PS constant mirror starting at row `start`.
    ///
    /// Returns whether any row actually changed. Same redundant-set
    /// semantics as [`Self::write_vs_constants`].
    pub fn write_ps_constants(&mut self, start: u32, data: &[[f32; 4]]) -> bool {
        let start = start as usize;
        let end = (start + data.len()).min(CONSTANT_ROWS);
        if start >= end {
            return false;
        }
        let dst = &mut self.ps_constants[start..end];
        let src = &data[..end - start];
        let changed = rows_differ(dst, src);
        if changed {
            store_window(dst, src);
        }
        changed
    }

    pub const fn vs_constants_copy(&self) -> [[f32; 4]; CONSTANT_ROWS] {
        self.vs_constants
    }

    pub const fn ps_constants_copy(&self) -> [[f32; 4]; CONSTANT_ROWS] {
        self.ps_constants
    }

    /// Write `data` into the VS integer-constant mirror starting at row `start`.
    ///
    /// Returns whether any row changed. Same redundant-set semantics as
    /// [`Self::write_vs_constants`]; `i32` rows compare directly (no
    /// `to_bits` — integers have no NaN aliasing).
    pub fn write_vs_constants_i(&mut self, start: u32, data: &[[i32; 4]]) -> bool {
        write_window(&mut self.vs_constants_i, start, data)
    }

    /// Write `data` into the VS boolean-constant mirror starting at row `start`.
    ///
    /// Returns whether any value changed.
    pub fn write_vs_constants_b(&mut self, start: u32, data: &[i32]) -> bool {
        write_window(&mut self.vs_constants_b, start, data)
    }

    /// PS integer-constant analogue of [`Self::write_vs_constants_i`].
    pub fn write_ps_constants_i(&mut self, start: u32, data: &[[i32; 4]]) -> bool {
        write_window(&mut self.ps_constants_i, start, data)
    }

    /// PS boolean-constant analogue of [`Self::write_vs_constants_b`].
    pub fn write_ps_constants_b(&mut self, start: u32, data: &[i32]) -> bool {
        write_window(&mut self.ps_constants_b, start, data)
    }

    pub const fn vs_constants_i_copy(&self) -> [[i32; 4]; INT_CONSTANT_ROWS] {
        self.vs_constants_i
    }

    /// The VS integer-constant file as native-endian bytes.
    ///
    /// `INT_CONSTANT_ROWS` × `int4` = 256 B, ready to bind as the shader's
    /// `vs_i` buffer (slot 14). A fixed array (not a `Vec`) so the
    /// per-dirty-draw build never touches the allocator.
    pub fn vs_constants_i_bytes(&self) -> [u8; INT_CONSTANT_ROWS * 4 * 4] {
        int_file_bytes(&self.vs_constants_i)
    }

    pub const fn vs_constants_b_copy(&self) -> [i32; BOOL_CONSTANT_COUNT] {
        self.vs_constants_b
    }

    /// The VS boolean-constant file as a bitmask: bit N set ⇔ `bN` is TRUE.
    ///
    /// Bound as the shader's `vs_b` uniform (vertex slot 26).
    pub fn vs_constants_b_bits(&self) -> u32 {
        bool_file_bits(&self.vs_constants_b)
    }

    pub const fn ps_constants_i_copy(&self) -> [[i32; 4]; INT_CONSTANT_ROWS] {
        self.ps_constants_i
    }

    /// The PS integer-constant file as native-endian bytes (`ps_i`, fragment slot 11).
    pub fn ps_constants_i_bytes(&self) -> [u8; INT_CONSTANT_ROWS * 4 * 4] {
        int_file_bytes(&self.ps_constants_i)
    }

    pub const fn ps_constants_b_copy(&self) -> [i32; BOOL_CONSTANT_COUNT] {
        self.ps_constants_b
    }

    /// The PS boolean-constant file as a bitmask (`ps_b`, fragment slot 10).
    pub fn ps_constants_b_bits(&self) -> u32 {
        bool_file_bits(&self.ps_constants_b)
    }
}

/// An integer register file as native-endian bytes, one `int4` per row.
fn int_file_bytes(rows: &[[i32; 4]; INT_CONSTANT_ROWS]) -> [u8; INT_CONSTANT_ROWS * 4 * 4] {
    let mut out = [0u8; INT_CONSTANT_ROWS * 4 * 4];
    let mut off = 0;
    for row in rows {
        for &v in row {
            out[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            off += 4;
        }
    }
    out
}

/// A boolean register file as a bitmask: bit N set ⇔ `bN` is TRUE.
fn bool_file_bits(file: &[i32; BOOL_CONSTANT_COUNT]) -> u32 {
    let mut bits = 0u32;
    for (i, &v) in file.iter().enumerate() {
        if v != 0 {
            bits |= 1u32 << i;
        }
    }
    bits
}
