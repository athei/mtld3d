//! The stored form of a render pipeline: its two shader records and its state.
//!
//! [`crate::tagged`] has the encoding and the rules for a tag. As in
//! [`crate::shader_key::fields`], every writer destructures its whole struct
//! and every reader builds it from a full literal, so a field added to the
//! pipeline state does not compile until it has a tag here, with a default
//! that means the state a pipeline had before the field existed.

use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl::{PixelFormat, VERTEX_ATTRIBUTE_SLOTS, VertexFormat, VertexStepFunction},
    mtl_handle::MTLFunctionKind,
};
use mtld3d_types::MAX_STREAMS;
use xxhash_rust::xxh3::xxh3_64;

use crate::{
    pipeline_state::{
        ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, PipelineRsFlags,
        PipelineSnapshot, StreamLayout,
    },
    shader_key::CachedKind,
    tagged::{FieldReader, FieldWriter},
};

/// Tags of [`PipelineRecipe`]; the snapshot's function handles are of one process and have none.
mod tags {
    pub const VS: u8 = 1;
    pub const PS: u8 = 2;
    pub const VDECL_HASH: u8 = 3;
    pub const STREAM_LAYOUTS: u8 = 4;
    pub const COLOR_FORMAT: u8 = 5;
    pub const ATTACH: u8 = 6;
    pub const RS: u8 = 7;
    pub const EXTRA: u8 = 8;
    pub const PS_COLOR_OUT_MASK: u8 = 9;
    pub const SAMPLE_COUNT: u8 = 10;
    pub const VERTEX_ATTRS: u8 = 11;
}

/// Tags of [`ShaderRecordRef`].
mod reference {
    pub const KIND: u8 = 1;
    pub const KEY: u8 = 2;
}

/// Tags of [`PipelineRsBits`].
mod render_states {
    pub const FLAGS: u8 = 1;
    pub const SRC_BLEND: u8 = 2;
    pub const DST_BLEND: u8 = 3;
    pub const BLEND_OP: u8 = 4;
    pub const SRC_BLEND_ALPHA: u8 = 5;
    pub const DST_BLEND_ALPHA: u8 = 6;
    pub const BLEND_OP_ALPHA: u8 = 7;
    pub const COLOR_WRITE_MASK: u8 = 8;
    pub const COLOR_WRITE_MASK_EXT: u8 = 9;
}

/// Tags of [`ExtraColorAttachments`].
mod extra {
    pub const FORMATS: u8 = 1;
    pub const PRESENT_MASK: u8 = 2;
    pub const HAS_ALPHA_MASK: u8 = 3;
}

/// Tags of [`StreamLayout`].
mod layout {
    pub const STRIDE: u8 = 1;
    pub const STEP: u8 = 2;
    pub const STEP_RATE: u8 = 3;
}

/// Tags of [`VertexAttrDesc`].
mod attribute {
    pub const ATTR_INDEX: u8 = 1;
    pub const BUFFER_INDEX: u8 = 2;
    pub const OFFSET: u8 = 3;
    pub const FORMAT: u8 = 4;
}

/// Stable reference from a pipeline recipe to one shader source record.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderRecordRef {
    kind: CachedKind,
    key: u64,
}

impl ShaderRecordRef {
    #[must_use]
    pub const fn new(kind: CachedKind, key: u64) -> Self {
        Self { kind, key }
    }

    #[must_use]
    pub const fn kind(self) -> CachedKind {
        self.kind
    }

    #[must_use]
    pub const fn key(self) -> u64 {
        self.key
    }
}

/// Persistent description of one successfully-created render pipeline.
///
/// The stored snapshot always has null function handles. [`Self::resolve`]
/// installs functions compiled for the current Metal device before the
/// ordinary pipeline-state builder consumes it.
#[derive(PartialEq, Eq)]
pub struct PipelineRecipe {
    vs: ShaderRecordRef,
    ps: ShaderRecordRef,
    snapshot: PipelineSnapshot,
    vertex_attrs: Vec<VertexAttrDesc>,
}

impl PipelineRecipe {
    /// Capture one live pipeline without retaining either runtime function handle.
    #[must_use]
    pub fn from_snapshot(
        vs: ShaderRecordRef,
        ps: ShaderRecordRef,
        snapshot: &PipelineSnapshot,
        vertex_attrs: &[VertexAttrDesc],
    ) -> Self {
        let mut stored = snapshot.clone();
        stored.vs_fn = MetalHandle::NULL;
        stored.ps_fn = MetalHandle::NULL;
        stored.sample_count = stored.sample_count.max(1);
        stored.extra.has_alpha_mask &= stored.extra.present_mask;
        for index in 0..stored.extra.formats.len() {
            if !stored.extra.is_present(index) {
                stored.extra.formats[index] = ExtraColorAttachments::NONE.formats[index];
            }
        }
        Self {
            vs,
            ps,
            snapshot: stored,
            vertex_attrs: vertex_attrs.to_vec(),
        }
    }

    #[must_use]
    pub const fn vs(&self) -> ShaderRecordRef {
        self.vs
    }

    #[must_use]
    pub const fn ps(&self) -> ShaderRecordRef {
        self.ps
    }

    #[must_use]
    pub fn vertex_attrs(&self) -> &[VertexAttrDesc] {
        &self.vertex_attrs
    }

    /// Recreate the runtime snapshot using functions owned by the current device.
    #[must_use]
    pub fn resolve(
        &self,
        vs_fn: MetalHandle<MTLFunctionKind>,
        ps_fn: MetalHandle<MTLFunctionKind>,
    ) -> PipelineSnapshot {
        let mut snapshot = self.snapshot.clone();
        snapshot.vs_fn = vs_fn;
        snapshot.ps_fn = ps_fn;
        snapshot
    }

    /// Stable content identity of the recipe, the hash of its record.
    #[must_use]
    pub fn disk_key(&self) -> u64 {
        let mut bytes = Vec::new();
        self.encode(&mut bytes);
        xxh3_64(&bytes)
    }

    /// Content identity of the pipeline state alone, whichever shader records it names.
    #[must_use]
    pub fn state_key(&self) -> u64 {
        Self {
            vs: ShaderRecordRef::new(self.vs.kind, 0),
            ps: ShaderRecordRef::new(self.ps.kind, 0),
            snapshot: self.snapshot.clone(),
            vertex_attrs: self.vertex_attrs.clone(),
        }
        .disk_key()
    }

    /// Append the recipe as tagged fields.
    ///
    /// # Panics
    ///
    /// Panics for more vertex attributes than a tag can number.
    pub fn encode(&self, out: &mut Vec<u8>) {
        let Self {
            vs,
            ps,
            snapshot:
                PipelineSnapshot {
                    vs_fn: _,
                    ps_fn: _,
                    vdecl_hash,
                    stream_layouts,
                    color_format,
                    attach,
                    rs,
                    extra,
                    ps_color_out_mask,
                    sample_count,
                },
            vertex_attrs,
        } = self;
        let mut fields = FieldWriter::new(out);
        fields.nested(tags::VS, |fields| write_reference(fields, *vs));
        fields.nested(tags::PS, |fields| write_reference(fields, *ps));
        fields.scalar(tags::VDECL_HASH, *vdecl_hash, 0);
        fields.array(
            tags::STREAM_LAYOUTS,
            stream_layouts,
            |fields, tag, layout| fields.nested(tag, |fields| write_layout(fields, *layout)),
        );
        fields.scalar(
            tags::COLOR_FORMAT,
            *color_format as u32,
            DEFAULT_COLOR_FORMAT as u32,
        );
        fields.scalar(tags::ATTACH, attach.bits(), 0);
        fields.nested(tags::RS, |fields| write_render_states(fields, *rs));
        fields.nested(tags::EXTRA, |fields| write_extra(fields, *extra));
        fields.scalar(tags::PS_COLOR_OUT_MASK, *ps_color_out_mask, 0);
        fields.scalar(tags::SAMPLE_COUNT, *sample_count, 1);
        fields.array(tags::VERTEX_ATTRS, vertex_attrs, |fields, tag, attr| {
            fields.nested(tag, |fields| write_attribute(fields, *attr));
        });
    }

    /// Read what [`Self::encode`] wrote.
    ///
    /// `None` for a field or value this build does not know, and for a state
    /// no pipeline is built from.
    #[must_use]
    pub fn decode(record: &[u8]) -> Option<Self> {
        let recipe = FieldReader::read_all(record, |fields| {
            Some(Self {
                vs: fields.nested(tags::VS, read_reference)?,
                ps: fields.nested(tags::PS, read_reference)?,
                snapshot: PipelineSnapshot {
                    vs_fn: MetalHandle::NULL,
                    ps_fn: MetalHandle::NULL,
                    vdecl_hash: fields.scalar(tags::VDECL_HASH, 0)?,
                    stream_layouts: fields.array(
                        tags::STREAM_LAYOUTS,
                        StreamLayout::UNUSED,
                        |fields, tag| fields.nested(tag, read_layout),
                    )?,
                    color_format: read_format(fields, tags::COLOR_FORMAT)?,
                    attach: PipelineAttachFlags::from_bits(fields.scalar(tags::ATTACH, 0)?)?,
                    rs: fields.nested(tags::RS, read_render_states)?,
                    extra: fields.nested(tags::EXTRA, read_extra)?,
                    ps_color_out_mask: fields.scalar(tags::PS_COLOR_OUT_MASK, 0)?,
                    sample_count: fields.scalar(tags::SAMPLE_COUNT, 1)?,
                },
                vertex_attrs: fields.list(tags::VERTEX_ATTRS, MAX_ATTRIBUTES, |fields, tag| {
                    fields.nested(tag, read_attribute)
                })?,
            })
        })?;
        recipe.is_valid().then_some(recipe)
    }

    fn is_valid(&self) -> bool {
        self.vs.kind.is_vertex()
            && self.ps.kind.is_pixel()
            // An attachmentless sibling cannot serve a depth-only pass and
            // can fail pipeline validation. Keep useful cache records
            // while dropping these unused recipes from older writers.
            && (self.snapshot.has_depth()
                || self.snapshot.has_color_output()
                || self.snapshot.extra.present_mask != 0)
            && self.snapshot.sample_count != 0
            && self.snapshot.ps_color_out_mask & !0x0F == 0
            && self.snapshot.rs.color_write_mask & !0x0F == 0
            && self
                .snapshot
                .rs
                .color_write_mask_ext
                .iter()
                .all(|mask| mask & !0x0F == 0)
            && self.snapshot.extra.present_mask & !0x07 == 0
            && self.snapshot.extra.has_alpha_mask & !self.snapshot.extra.present_mask == 0
            && self
                .snapshot
                .stream_layouts
                .iter()
                .all(|layout| layout.stride != 0 || *layout == StreamLayout::UNUSED)
            && self.vertex_attrs.iter().all(|attr| {
                attr.attr_index < VERTEX_ATTRIBUTE_SLOTS
                    && attr.buffer_index < MAX_STREAMS
                    && attr.format != VertexFormat::Invalid
                    && self.snapshot.stream_layouts[attr.buffer_index as usize].is_used()
            })
    }
}

/// The colour format a stored recipe names by leaving the field out.
const DEFAULT_COLOR_FORMAT: PixelFormat = PixelFormat::Bgra8Unorm;
/// Attributes a recipe may have, one per slot of the vertex descriptor.
const MAX_ATTRIBUTES: u8 = VERTEX_ATTRIBUTE_SLOTS.to_le_bytes()[0];

const _: () = assert!(MAX_ATTRIBUTES as u32 == VERTEX_ATTRIBUTE_SLOTS);

fn write_reference(fields: &mut FieldWriter<'_>, reference: ShaderRecordRef) {
    let ShaderRecordRef { kind, key } = reference;
    fields.required(reference::KIND, kind as u8);
    fields.required(reference::KEY, key);
}

fn read_reference(fields: &mut FieldReader<'_>) -> Option<ShaderRecordRef> {
    Some(ShaderRecordRef {
        kind: CachedKind::from_byte(fields.required(reference::KIND)?)?,
        key: fields.required(reference::KEY)?,
    })
}

fn write_render_states(fields: &mut FieldWriter<'_>, states: PipelineRsBits) {
    let PipelineRsBits {
        flags,
        src_blend,
        dst_blend,
        blend_op,
        src_blend_alpha,
        dst_blend_alpha,
        blend_op_alpha,
        color_write_mask,
        color_write_mask_ext,
    } = states;
    fields.scalar(render_states::FLAGS, flags.bits(), 0);
    fields.scalar(render_states::SRC_BLEND, src_blend, 0);
    fields.scalar(render_states::DST_BLEND, dst_blend, 0);
    fields.scalar(render_states::BLEND_OP, blend_op, 0);
    fields.scalar(render_states::SRC_BLEND_ALPHA, src_blend_alpha, 0);
    fields.scalar(render_states::DST_BLEND_ALPHA, dst_blend_alpha, 0);
    fields.scalar(render_states::BLEND_OP_ALPHA, blend_op_alpha, 0);
    fields.scalar(render_states::COLOR_WRITE_MASK, color_write_mask, 0);
    fields.array(
        render_states::COLOR_WRITE_MASK_EXT,
        &color_write_mask_ext,
        |fields, tag, mask| fields.scalar(tag, *mask, 0),
    );
}

fn read_render_states(fields: &mut FieldReader<'_>) -> Option<PipelineRsBits> {
    Some(PipelineRsBits {
        flags: PipelineRsFlags::from_bits(fields.scalar(render_states::FLAGS, 0)?)?,
        src_blend: fields.scalar(render_states::SRC_BLEND, 0)?,
        dst_blend: fields.scalar(render_states::DST_BLEND, 0)?,
        blend_op: fields.scalar(render_states::BLEND_OP, 0)?,
        src_blend_alpha: fields.scalar(render_states::SRC_BLEND_ALPHA, 0)?,
        dst_blend_alpha: fields.scalar(render_states::DST_BLEND_ALPHA, 0)?,
        blend_op_alpha: fields.scalar(render_states::BLEND_OP_ALPHA, 0)?,
        color_write_mask: fields.scalar(render_states::COLOR_WRITE_MASK, 0)?,
        color_write_mask_ext: fields.array(
            render_states::COLOR_WRITE_MASK_EXT,
            0,
            |fields, tag| fields.scalar(tag, 0),
        )?,
    })
}

fn write_extra(fields: &mut FieldWriter<'_>, targets: ExtraColorAttachments) {
    let ExtraColorAttachments {
        formats,
        present_mask,
        has_alpha_mask,
    } = targets;
    fields.array(extra::FORMATS, &formats, |fields, tag, format| {
        fields.scalar(tag, *format as u32, DEFAULT_COLOR_FORMAT as u32);
    });
    fields.scalar(extra::PRESENT_MASK, present_mask, 0);
    fields.scalar(extra::HAS_ALPHA_MASK, has_alpha_mask, 0);
}

fn read_extra(fields: &mut FieldReader<'_>) -> Option<ExtraColorAttachments> {
    Some(ExtraColorAttachments {
        formats: fields.array(extra::FORMATS, DEFAULT_COLOR_FORMAT, read_format)?,
        present_mask: fields.scalar(extra::PRESENT_MASK, 0)?,
        has_alpha_mask: fields.scalar(extra::HAS_ALPHA_MASK, 0)?,
    })
}

fn read_format(fields: &mut FieldReader<'_>, tag: u8) -> Option<PixelFormat> {
    PixelFormat::from_repr(fields.scalar(tag, DEFAULT_COLOR_FORMAT as u32)?)
}

fn write_layout(fields: &mut FieldWriter<'_>, stream: StreamLayout) {
    let StreamLayout {
        stride,
        step,
        step_rate,
    } = stream;
    let unused = StreamLayout::UNUSED;
    fields.scalar(layout::STRIDE, stride, unused.stride);
    fields.scalar(layout::STEP, step as u32, unused.step as u32);
    fields.scalar(layout::STEP_RATE, step_rate, unused.step_rate);
}

fn read_layout(fields: &mut FieldReader<'_>) -> Option<StreamLayout> {
    let unused = StreamLayout::UNUSED;
    Some(StreamLayout {
        stride: fields.scalar(layout::STRIDE, unused.stride)?,
        step: VertexStepFunction::from_repr(fields.scalar(layout::STEP, unused.step as u32)?)?,
        step_rate: fields.scalar(layout::STEP_RATE, unused.step_rate)?,
    })
}

fn write_attribute(fields: &mut FieldWriter<'_>, attr: VertexAttrDesc) {
    let VertexAttrDesc {
        attr_index,
        buffer_index,
        offset,
        format,
    } = attr;
    fields.scalar(attribute::ATTR_INDEX, attr_index, 0);
    fields.scalar(attribute::BUFFER_INDEX, buffer_index, 0);
    fields.scalar(attribute::OFFSET, offset, 0);
    // Always there, so an attribute is never empty and keeps its place in the list.
    fields.required(attribute::FORMAT, format as u32);
}

fn read_attribute(fields: &mut FieldReader<'_>) -> Option<VertexAttrDesc> {
    Some(VertexAttrDesc {
        attr_index: fields.scalar(attribute::ATTR_INDEX, 0)?,
        buffer_index: fields.scalar(attribute::BUFFER_INDEX, 0)?,
        offset: fields.scalar(attribute::OFFSET, 0)?,
        format: VertexFormat::from_repr(fields.required(attribute::FORMAT)?)?,
    })
}

#[cfg(test)]
mod tests;
