//! DXSO intermediate representation, produced by `parser::parse` and consumed by the MSL emitter.
//!
//! Covers the subset of Shader Model 2.0 we actually need.

use std::fmt;

pub use mtld3d_shared::shader_create::DeclUsage;

use super::opcode::Opcode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderType {
    Vertex,
    Pixel,
}

impl ShaderType {
    /// The stage prefix of the shader's profile name, `vs` or `ps`.
    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Vertex => "vs",
            Self::Pixel => "ps",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RegKind {
    Temp,
    Input,
    Const,
    Addr,
    RastOut,
    AttrOut,
    /// A texture coordinate output `oTN`, in `vs_3_0` any output `oN`.
    ///
    /// The two share register type 6 (`D3DSPR_TEXCRDOUT`, `D3DSPR_OUTPUT`). In
    /// `vs_3_0` the semantic comes from a matching `dcl_<usage> oN`
    /// declaration, where SM2 has it in the register kind.
    TexcoordOut,
    ConstInt,
    ColorOut,
    DepthOut,
    Sampler,
    ConstBool,
    Loop,
    TempFloat16,
    MiscType,
    Label,
    Predicate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register {
    pub kind: RegKind,
    pub index: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureType {
    Unknown,
    Texture2D,
    TextureCube,
    Texture3D,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declaration {
    /// A vertex/fragment input or output with a usage semantic (Position, Color, Texcoord, …).
    Semantic {
        usage: DeclUsage,
        usage_index: u32,
        reg: Register,
        /// The lanes of `reg` the semantic occupies, from the dcl token's write mask.
        ///
        /// Several semantics can share one SM3 output or input register, each
        /// in its own lanes (`dcl_texcoord0 o1.xy; dcl_texcoord1 o1.zw`).
        mask: WriteMask,
        mods: DstMods,
    },
    /// A PS sampler declaration carrying the expected texture dimensionality.
    Sampler {
        texture_type: TextureType,
        reg: Register,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DefConstant {
    pub reg: Register,
    pub value: [f32; 4],
}

/// Integer constant declared via `defi iN, x, y, z, w`.
///
/// Used to hold loop-counter limits (`loop aL, iN` reads `iN.x` for
/// iteration count, `iN.y` for initial `aL`, `iN.z` for step) and `rep`
/// counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefIntConstant {
    pub reg: Register,
    pub value: [i32; 4],
}

/// A `defb bN, value` shader-defined boolean constant.
#[derive(Debug, PartialEq, Eq)]
pub struct DefBoolConstant {
    pub reg: Register,
    pub value: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrcModifier {
    None,
    Neg,
    Bias,
    BiasNeg,
    Sign,
    SignNeg,
    Comp,
    X2,
    X2Neg,
    Dz,
    Dw,
    Abs,
    AbsNeg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swizzle(pub [u8; 4]);

impl Swizzle {
    pub const IDENTITY: Self = Self([0, 1, 2, 3]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteMask(pub u8);

impl WriteMask {
    pub const ALL: Self = Self(0b1111);
    pub const fn covers(self, component: u8) -> bool {
        self.0 & (1 << component) != 0
    }
}

/// The register whose first swizzled lane a relative operand adds to its register number.
///
/// It is `a0` or `aL`; the emitters refuse any other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelativeAddr {
    pub reg: Register,
    pub swizzle: Swizzle,
}

bitflags::bitflags! {
    /// Destination result modifiers (`D3DSPDM_*`), packed from token bits 20-23.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DstMods: u8 {
        /// `_sat` — clamp the result to `[0, 1]`.
        const SATURATE = 1 << 0;
        /// `_pp` — partial-precision hint (parsed; the emitter ignores it).
        const PARTIAL_PRECISION = 1 << 1;
        /// `_centroid`: an input keeps to the covered part of a pixel with multisampling.
        ///
        /// Only a declaration has it. The MSL emitter ignores it.
        const CENTROID = 1 << 2;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DstOperand {
    pub reg: Register,
    pub write_mask: WriteMask,
    pub mods: DstMods,
    pub shift_scale: i8,
    /// Set for an output of `vs_3_0` written as `o[aL + N]`, where `reg` is `oN`.
    ///
    /// The parser refuses every other destination with relative addressing.
    pub rel_addr: Option<RelativeAddr>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrcOperand {
    pub reg: Register,
    pub swizzle: Swizzle,
    pub modifier: SrcModifier,
    pub rel_addr: Option<RelativeAddr>,
}

/// D3D9 comparison-function selector (`D3DSPC_*`).
///
/// Encoded in the instruction-token bits 16-23 of `ifc` / `breakc` /
/// `setp`. The numeric values match Microsoft's `D3DSHADER_COMPARISON`
/// enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpFunc {
    Gt = 1,
    Eq = 2,
    Ge = 3,
    Lt = 4,
    Ne = 5,
    Le = 6,
}

impl CmpFunc {
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        Some(match raw {
            1 => Self::Gt,
            2 => Self::Eq,
            3 => Self::Ge,
            4 => Self::Lt,
            5 => Self::Ne,
            6 => Self::Le,
            _ => return None,
        })
    }

    /// MSL operator for the comparison.
    #[must_use]
    pub const fn op(self) -> &'static str {
        match self {
            Self::Gt => ">",
            Self::Eq => "==",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Ne => "!=",
            Self::Le => "<=",
        }
    }
}

bitflags::bitflags! {
    /// Per-instruction control-token flags.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct InstrFlags: u8 {
        /// SM2.x / SM3 predicated execution (control-token bit 28).
        ///
        /// The gating operand is carried separately in
        /// `Instruction::predicate`.
        const PREDICATED = 1 << 0;
        /// `texldp` — the `D3DSI_TEXLD_PROJECT` control modifier (bit 16) on a SM2+ `texld`.
        ///
        /// The coordinate is divided by its `.w` before sampling. Clear for
        /// every other opcode (and for plain `texld`).
        const TEX_PROJECTED = 1 << 1;
        /// `D3DSI_COISSUE` (bit 30): co-issued with the preceding instruction.
        ///
        /// The pairing is on the `ps_1_x` vector/scalar pipes. Only `cnd`
        /// honours it — a co-issued non-alpha `cnd` (`ps_1_1`..`1_3`) selects
        /// src1.
        const COISSUE = 1 << 2;
        /// `texldb`: the `D3DSI_TEXLD_BIAS` control modifier (bit 17) on a SM2+ `texld`.
        ///
        /// The coordinate's `.w` is added to the sampler-state LOD bias at
        /// the sample site. Clear for every other opcode (and for plain
        /// `texld` / `texldp`).
        const TEX_BIASED = 1 << 3;
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Instruction {
    pub opcode: Opcode,
    pub dst: Option<DstOperand>,
    pub srcs: Vec<SrcOperand>,
    pub flags: InstrFlags,
    /// The predicate source operand parsed when `InstrFlags::PREDICATED` is set.
    ///
    /// SM3 has a single predicate register `p0`, but the operand carries a
    /// swizzle (which lane(s) gate the write) and an optional `Not` modifier.
    /// `None` when the instruction is not predicated.
    pub predicate: Option<SrcOperand>,
    /// Comparison function for `ifc` / `breakc` / `setp` opcodes; `None` for everything else.
    ///
    /// Decoded from the instruction token's bits 16-23.
    pub cmp_func: Option<CmpFunc>,
}

impl Instruction {
    /// The texture stage whose `D3DTTFF_PROJECTED` flag this instruction reads, if any.
    ///
    /// `ps_1_0` to `ps_1_3` divide a `tex` coordinate by its `.w` when the
    /// stage's flag is set, and `texbem` / `texbeml` divide the coordinate of
    /// the stage they sample, whatever the version: only those versions carry
    /// the two opcodes. `ps_1_4` projects through the DZ/DW source modifiers
    /// and SM2 and later ignore the flag. The stage is the destination
    /// register's number.
    pub(super) fn projected_stage(&self, major: u8, minor: u8) -> Option<u16> {
        let reads_flag = match self.opcode {
            Opcode::TexLd => major == 1 && minor < 4,
            Opcode::TexBem | Opcode::TexBemL => true,
            _ => false,
        };
        if !reads_flag {
            return None;
        }
        self.dst.as_ref().map(|dst| dst.reg.index)
    }

    /// The registers the instruction names: its destination, then its sources.
    pub(super) fn registers(&self) -> impl Iterator<Item = Register> + '_ {
        self.dst
            .iter()
            .map(|dst| dst.reg)
            .chain(self.srcs.iter().map(|src| src.reg))
    }
}

#[derive(Debug)]
pub struct DxsoProgram {
    /// Original tokens shared with `GetFunction` and persistent cache recipes.
    pub(super) bytecode: std::sync::Arc<[u32]>,
    pub shader_type: ShaderType,
    pub major: u8,
    pub minor: u8,
    pub declarations: Vec<Declaration>,
    pub def_constants: Vec<DefConstant>,
    pub def_int_constants: Vec<DefIntConstant>,
    pub def_bool_constants: Vec<DefBoolConstant>,
    pub instructions: Vec<Instruction>,
    /// SM2.x / SM3 subroutines: `Label N` / `Ret` pairs.
    ///
    /// The body between them lives here keyed by label index, and the emitter
    /// inline-expands at each `Call sN` or `CallNz`. Empty for shaders that
    /// don't use subroutines.
    pub subroutines: std::collections::BTreeMap<u32, Vec<Instruction>>,
}

impl DxsoProgram {
    #[must_use]
    pub const fn bytecode(&self) -> &std::sync::Arc<[u32]> {
        &self.bytecode
    }

    /// Whether a pixel shader declares an input register with a usage the D3D9 validator forbids.
    ///
    /// The only forbidden case is `dcl_position0 v#`: the rasterizer position
    /// (`POSITION`, usage index 0) arrives in the special `vPos` register, not
    /// a `v#` input, so declaring it on a general input is invalid and
    /// `CreatePixelShader` must reject it. Higher position indices
    /// (`dcl_position1 v#`, …) are ordinary user semantics and are valid: a
    /// `dcl_position0` pixel shader yields `D3DERR_INVALIDCALL` while a
    /// `dcl_position1` shader yields `S_OK`. Always `false` for a vertex
    /// shader.
    ///
    /// SM3 only: SM1/SM2 pixel-shader `dcl` tokens encode the semantic by
    /// register type (v# = color, t# = texcoord), so their usage bits must NOT
    /// be read as a forbidden POSITION — `dcl v0` in `ps_2_0` (usage bits 0) is a
    /// valid color input, not `dcl_position0`.
    #[must_use]
    pub fn has_invalid_pixel_input_decl(&self) -> bool {
        if self.shader_type != ShaderType::Pixel || self.major < 3 {
            return false;
        }
        self.declarations.iter().any(|d| {
            matches!(
                d,
                Declaration::Semantic {
                    usage: DeclUsage::Position,
                    usage_index: 0,
                    reg: Register {
                        kind: RegKind::Input,
                        ..
                    },
                    ..
                }
            )
        })
    }

    /// Highest float constant register `cN` the shader reads out of the uniform buffer.
    ///
    /// Matrix instructions span multiple consecutive rows starting from their
    /// second source, so their range is expanded to cover the whole matrix.
    /// Subroutine bodies count: a `call` is inline-expanded at emit time, so a
    /// constant read there lands in the emitted function like any other.
    ///
    /// A row a `def c` declaration supplies is emitted as an MSL local and
    /// never reaches the buffer, so a plain read of one does not count. A
    /// matrix source spans rows the declaration cannot cover, so it counts
    /// whatever its first row is.
    ///
    /// A relative read of a vertex shader names no row: the shader holds the
    /// sum against the rows bound, and its base may lie outside the file. A
    /// pixel shader has such a read only here (D3D9 refuses it), and its base
    /// counts.
    #[must_use]
    pub fn max_const_reg(&self) -> Option<u16> {
        let defined: std::collections::BTreeSet<u16> =
            self.def_constants.iter().map(|d| d.reg.index).collect();
        let mut max: Option<u16> = None;
        for inst in self
            .instructions
            .iter()
            .chain(self.subroutines.values().flatten())
        {
            let (mat_src_idx, mat_rows) = match inst.opcode {
                Opcode::M4x4 | Opcode::M3x4 => (Some(1usize), 4u16),
                Opcode::M4x3 | Opcode::M3x3 => (Some(1usize), 3u16),
                Opcode::M3x2 => (Some(1usize), 2u16),
                _ => (None, 1u16),
            };
            for (i, src) in inst.srcs.iter().enumerate() {
                let is_relative = self.shader_type == ShaderType::Vertex && src.rel_addr.is_some();
                if src.reg.kind != RegKind::Const || is_relative {
                    continue;
                }
                let span = if mat_src_idx == Some(i) { mat_rows } else { 1 };
                if span == 1 && src.rel_addr.is_none() && defined.contains(&src.reg.index) {
                    continue;
                }
                let top = src.reg.index + span - 1;
                max = Some(max.map_or(top, |m| m.max(top)));
            }
        }
        max
    }

    /// Highest register index the shader touches in one constant register file.
    ///
    /// `ConstInt` → `iN`, `ConstBool` → `bN`. Scans instruction sources (main
    /// body and subroutines) plus any matching `defi` declaration. Float
    /// (`Const`) is handled by [`Self::max_const_reg`], which also expands
    /// matrix instructions. Returns `None` when the file is untouched.
    #[must_use]
    pub fn max_const_index(&self, kind: RegKind) -> Option<u16> {
        let src_max = self
            .instructions
            .iter()
            .chain(self.subroutines.values().flatten())
            .flat_map(|inst| inst.srcs.iter())
            .filter(|s| s.reg.kind == kind)
            .map(|s| s.reg.index)
            .max();
        let def_max = match kind {
            RegKind::ConstInt => self.def_int_constants.iter().map(|d| d.reg.index).max(),
            RegKind::ConstBool => self.def_bool_constants.iter().map(|d| d.reg.index).max(),
            _ => None,
        };
        src_max.into_iter().chain(def_max).max()
    }

    /// Highest float constant register `cN` the shader names, by a read or by a `def`.
    ///
    /// [`Self::max_const_reg`] widened by the `def` rows, which it leaves out
    /// because they never reach the buffer. `None` when the shader names no
    /// float constant at all.
    #[must_use]
    pub fn max_float_register(&self) -> Option<u16> {
        self.max_const_reg()
            .into_iter()
            .chain(self.def_constants.iter().map(|d| d.reg.index))
            .max()
    }

    /// The constant register the shader addresses past its shader model's register file, if any.
    ///
    /// `Create{Vertex,Pixel}Shader` must reject such a shader with
    /// `D3DERR_INVALIDCALL`. Float files: `vertex_float_rows` for any vertex
    /// shader (the device's `MaxVertexShaderConst`: 256 on a hardware device,
    /// 8192 on a software or mixed one) and 8 / 32 / 224 for pixel shader
    /// model 1 / 2 / 3. Integer (`iN`) and boolean (`bN`)
    /// files hold 16 registers each and only exist from `vs_2_0` / `ps_2_x`
    /// onward (`ps_2_x` is version 2.1, the model the static flow control in
    /// `PS20Caps` serves), so any integer or boolean register in an earlier
    /// model (notably a `ps_2_0` using `defi` / `defb`) is itself out of
    /// range. When several files overflow, the float file is reported first,
    /// then the integer file, then the boolean file.
    ///
    /// The base of a vertex shader's relative read has no limit, as on
    /// Windows: `c[a0.x + 1648]` is a shader for a hardware device too.
    #[must_use]
    pub fn constant_register_violation(
        &self,
        vertex_float_rows: u16,
    ) -> Option<ConstRegisterViolation> {
        let is_vertex = self.shader_type == ShaderType::Vertex;
        let float_limit: u16 = if is_vertex {
            vertex_float_rows
        } else {
            match self.major {
                0 | 1 => 8,
                2 => 32,
                _ => 224,
            }
        };
        let has_int_bool_files = if is_vertex {
            self.major >= 2
        } else {
            (self.major, self.minor) >= (2, 1)
        };
        let int_bool_limit: u16 = if has_int_bool_files { 16 } else { 0 };
        [
            (ConstFile::Float, self.max_float_register(), float_limit),
            (
                ConstFile::Int,
                self.max_const_index(RegKind::ConstInt),
                int_bool_limit,
            ),
            (
                ConstFile::Bool,
                self.max_const_index(RegKind::ConstBool),
                int_bool_limit,
            ),
        ]
        .into_iter()
        .find_map(|(file, max, limit)| {
            let max_index = max.filter(|&m| m >= limit)?;
            Some(ConstRegisterViolation {
                file,
                max_index,
                limit,
                shader_type: self.shader_type,
                major: self.major,
                minor: self.minor,
            })
        })
    }

    /// Every instruction the emitter walks: the main body first, then each subroutine body.
    ///
    /// A `call` inline-expands at emit time, so an instruction inside a
    /// subroutine lands in the emitted function exactly like one in the main
    /// body. Any question of the form "does this shader use X" has to ask
    /// both lists, or a shader that only reaches X through a `call` answers
    /// no.
    pub(super) fn all_instructions(&self) -> impl Iterator<Item = &Instruction> {
        self.instructions
            .iter()
            .chain(self.subroutines.values().flatten())
    }

    /// Whether any instruction reads a constant via relative addressing (`c[a0.<swiz> + N]`).
    ///
    /// Such shaders — notably `WoW` M2 skinning VSes that index a bone-matrix
    /// palette by per-vertex `BLENDINDICES` — read slots beyond what
    /// `max_const_reg` can see statically. A draw with such a vertex shader
    /// binds every row that can be anything but zero and tells the shader how
    /// many those are; a pixel shader gets its whole file. Subroutine bodies
    /// count for the same reason they do in `max_const_reg`.
    #[must_use]
    pub fn uses_relative_const_addressing(&self) -> bool {
        self.all_instructions().any(|inst| {
            inst.srcs
                .iter()
                .any(|s| s.reg.kind == RegKind::Const && s.rel_addr.is_some())
        })
    }

    /// True when a `ps_3_0` program declares the `vPos` register.
    ///
    /// `vPos` is `MiscType` register 0, identified by index rather than by the
    /// `dcl` token's usage. The emitter gates the fragment argument on it and
    /// the draw path gates the render-scale variant and its uniform on it.
    #[must_use]
    pub fn reads_vpos(&self) -> bool {
        self.declarations.iter().any(|decl| {
            matches!(decl, Declaration::Semantic { reg, .. }
                if reg.kind == RegKind::MiscType && reg.index == 0)
        })
    }

    /// Whether the pixel shader writes the fragment depth.
    ///
    /// An `oDepth` destination, or an SM1 op that writes the depth as a side
    /// effect (`texdepth`, `texm3x2depth`). The emitter declares a depth
    /// output only for such a shader, so a key flag that drops the output
    /// (`VariantFlags::NO_DEPTH_ATTACHMENT`) means nothing to any other.
    #[must_use]
    pub fn writes_depth(&self) -> bool {
        self.all_instructions().any(|inst| {
            matches!(inst.opcode, Opcode::TexDepth | Opcode::TexM3x2Depth)
                || inst
                    .dst
                    .as_ref()
                    .is_some_and(|dst| dst.reg.kind == RegKind::DepthOut)
        })
    }

    /// Bit `i` set when an instruction reads texture stage `i`'s `D3DTTFF_PROJECTED` flag.
    ///
    /// `ps_1_0` to `ps_1_3` `tex` reads it for its destination stage, and
    /// `texbem` / `texbeml` for the stage they sample. Zero for a vertex
    /// shader and for every pixel shader from `ps_1_4` on.
    #[must_use]
    pub fn projected_stage_mask(&self) -> u8 {
        if self.shader_type != ShaderType::Pixel {
            return 0;
        }
        self.all_instructions()
            .filter_map(|inst| inst.projected_stage(self.major, self.minor))
            .filter(|stage| *stage < 8)
            .fold(0, |mask, stage| mask | (1 << stage))
    }

    /// Whether the pixel shader reads the diffuse or specular colour varying.
    ///
    /// SM1 and SM2 read input register `vN` as colour `N` with or without a
    /// `dcl`, so any input operand counts. SM3 reads a colour through a
    /// `dcl_color0` or `dcl_color1` input, and reads an input register no
    /// `dcl` names as colour `N` too. `D3DSHADE_FLAT` changes only how those
    /// two varyings interpolate (`VariantFlags::FLAT_SHADE`), so it means
    /// nothing to a shader that reads neither. Always `false` for a vertex
    /// shader.
    ///
    /// This restates the mapping of `link::PsInputs::build` and the emitter's
    /// fallback for an undeclared input; a test in `dxso::reads` checks it
    /// against the emitted MSL. An SM3 `dcl_color0` or `dcl_color1` counts
    /// even when no instruction reads it, which keeps the flag for nothing.
    #[must_use]
    pub fn reads_color_input(&self) -> bool {
        if self.shader_type != ShaderType::Pixel {
            return false;
        }
        let mut inputs = self
            .all_instructions()
            .flat_map(Instruction::registers)
            .filter(|reg| reg.kind == RegKind::Input);
        if self.major != 3 {
            return inputs.next().is_some();
        }
        let declares = |index: u16| {
            self.declarations.iter().any(|decl| {
                matches!(decl, Declaration::Semantic { reg, .. }
                    if reg.kind == RegKind::Input && reg.index == index)
            })
        };
        let declares_color = self.declarations.iter().any(|decl| {
            matches!(
                decl,
                Declaration::Semantic {
                    usage: DeclUsage::Color,
                    usage_index: 0 | 1,
                    reg: Register {
                        kind: RegKind::Input,
                        ..
                    },
                    ..
                }
            )
        });
        declares_color || inputs.any(|reg| !declares(reg.index))
    }

    /// Whether any instruction reads an integer-constant register (`iN`) not declared by `defi`.
    ///
    /// That is a *dynamic* integer constant fed by `SetVertexShaderConstantI`.
    /// `defi` constants are baked into the MSL as locals, but a dynamic `iN`
    /// (typically a `loop aL, iN` / `rep iN` counter) needs the runtime
    /// integer-constant buffer uploaded and bound; draws that bind such a
    /// shader gate that bind on this flag, and the emitter gates the
    /// declaration of the `vs_i` / `ps_i` argument on it. Subroutine bodies
    /// count: a `call` inline-expands them into the entry point, so a `rep
    /// iN` reached only through a `call` still reads the argument.
    #[must_use]
    pub fn uses_dynamic_int_constants(&self) -> bool {
        let defined: std::collections::BTreeSet<u16> =
            self.def_int_constants.iter().map(|d| d.reg.index).collect();
        self.instructions
            .iter()
            .chain(self.subroutines.values().flatten())
            .any(|inst| {
                inst.srcs
                    .iter()
                    .any(|s| s.reg.kind == RegKind::ConstInt && !defined.contains(&s.reg.index))
            })
    }

    /// Whether any instruction reads a boolean constant no `defb` defines.
    ///
    /// Such a `bN` is fed by `SetVertexShaderConstantB`, typically as the
    /// condition of a static `if`; draws that bind these shaders upload the
    /// boolean-constant bitmask.
    #[must_use]
    pub fn uses_dynamic_bool_constants(&self) -> bool {
        let defined: std::collections::BTreeSet<u16> = self
            .def_bool_constants
            .iter()
            .map(|d| d.reg.index)
            .collect();
        self.instructions
            .iter()
            .chain(self.subroutines.values().flatten())
            .any(|inst| {
                inst.srcs
                    .iter()
                    .any(|s| s.reg.kind == RegKind::ConstBool && !defined.contains(&s.reg.index))
            })
    }

    /// Whether any instruction is a bump/environment-mapping op (`texbem`/`texbeml`/`bem`).
    ///
    /// Such shaders read the per-stage bump matrix + luminance scale/offset
    /// from a dedicated PS uniform; draws that bind them must upload that
    /// uniform (the d3d9 side gates the slot-12 bind on this).
    #[must_use]
    pub fn uses_bump_env(&self) -> bool {
        self.instructions
            .iter()
            .any(|inst| matches!(inst.opcode, Opcode::TexBem | Opcode::TexBemL | Opcode::Bem))
    }

    /// Bitmask of the colour-output registers `oC0..oC3` this pixel shader writes.
    ///
    /// Bit `i` is set when any instruction in the main body or a subroutine
    /// has `oCi` as its destination. `ps_1_x` has no `oC` register (the result
    /// is whatever `r0` holds at the end), so SM1 programs report bit 0. A
    /// write to an index above 3 is outside the D3D9 limit of four
    /// simultaneous render targets and is ignored here, with a one-shot warn.
    /// Always bit 0 for a vertex shader.
    #[must_use]
    pub fn color_out_mask(&self) -> u8 {
        if self.shader_type != ShaderType::Pixel || self.major < 2 {
            return 1;
        }
        let mut mask = 0u8;
        let bodies = core::iter::once(&self.instructions).chain(self.subroutines.values());
        for inst in bodies.flatten() {
            let Some(dst) = inst.dst.as_ref() else {
                continue;
            };
            if dst.reg.kind != RegKind::ColorOut {
                continue;
            }
            match dst.reg.index {
                i @ 0..=3 => mask |= 1 << i,
                other => {
                    mtld3d_shared::log_once_warn_by!(
                        target: super::LOG_TARGET,
                        key: u64::from(other),
                        "dxso: PS writes oC{other}, beyond the four D3D9 render targets → write ignored"
                    );
                }
            }
        }
        mask
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DxsoError {
    /// Bytecode ended before the program was complete.
    Truncated,
    /// First token was not recognizable as a shader header.
    InvalidHeader,
    /// Shader Model outside the SM1/SM2/SM3 range we model.
    ///
    /// Or an out-of-range minor, e.g. `vs_1_0` / `ps_1_5`.
    UnsupportedShaderModel { major: u8, minor: u8 },
    /// Opcode byte doesn't map to any known SM1-3 opcode.
    UnknownOpcode(u16),
    /// Register type bits don't map to any known register kind.
    UnknownRegisterType(u32),
    /// Relative-addressed destination operand other than an output of `vs_3_0` by `a0` or `aL`.
    UnsupportedRelativeAddressing,
    /// A `label`, `call` or `callnz` whose first operand is no label register.
    InvalidLabel,
    /// Declaration usage byte doesn't map to any known D3DDECLUSAGE.
    UnknownDeclUsage(u8),
}

/// One constant register file of a shader model.
#[derive(Debug, PartialEq, Eq)]
pub enum ConstFile {
    /// Float constants, `cN`.
    Float,
    /// Integer constants, `iN`.
    Int,
    /// Boolean constants, `bN`.
    Bool,
}

impl ConstFile {
    /// The register-name prefix of the file in shader assembly.
    #[must_use]
    pub const fn prefix(&self) -> char {
        match self {
            Self::Float => 'c',
            Self::Int => 'i',
            Self::Bool => 'b',
        }
    }
}

/// A constant register a shader addresses past its shader model's register file.
///
/// Displays as `vs_3_0 uses c256, limit 256`: the shader's profile name, the
/// highest index the shader uses in the file, and the number of registers the
/// model gives that file. Version 2.1 is the `vs_2_x` / `ps_2_x` profile.
#[derive(Debug, PartialEq, Eq)]
pub struct ConstRegisterViolation {
    pub file: ConstFile,
    /// Highest index the shader uses in `file`.
    pub max_index: u16,
    /// Registers the shader model gives `file`; every index at or past it is out of range.
    pub limit: u16,
    pub shader_type: ShaderType,
    pub major: u8,
    pub minor: u8,
}

impl fmt::Display for ConstRegisterViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}_{}_", self.shader_type.prefix(), self.major)?;
        if (self.major, self.minor) == (2, 1) {
            f.write_str("x")?;
        } else {
            write!(f, "{}", self.minor)?;
        }
        write!(
            f,
            " uses {}{}, limit {}",
            self.file.prefix(),
            self.max_index,
            self.limit
        )
    }
}
