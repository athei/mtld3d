//! Unit tests for the on-disk shader-cache binary format.
//!
//! Hand-built files cover the round trips, the damage paths (torn tail, flipped chunk-header
//! bit, scrambled zstd frame, unknown chunk kind, unknown field tag, stray file header),
//! duplicate keys and a header-only file. Every one of those but the scrambled-frame case pins
//! the `needs_compaction` verdict the pre-warm rewrite keys off. The file-level tests write real
//! files under the system temp root and pin that many writers reaching a cold cache together
//! still produce one header. Further tests cover header validation, the read-only inventory
//! reader, and a stored file of this format that every later build has to read.

use std::sync::Arc;

use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl::{PixelFormat, VertexFormat, VertexStepFunction},
};
use mtld3d_types::MAX_STREAMS;

use super::*;
use crate::{
    dxso::{
        FfStage, FfStageFlags, FfVsFlags, VariantFlags, VariantKey, VsSamplerKinds, air::Emitter,
    },
    pipeline_state::{
        ExtraColorAttachments, PipelineAttachFlags, PipelineRsBits, PipelineSnapshot, StreamLayout,
    },
    shader_key::{
        fields::{read_fixed_pixel, read_fixed_vertex},
        input::ShaderInput,
    },
    tagged::{FieldReader, FieldWriter},
};

/// A cache file of format 23 with the records of [`stored_shaders`] and [`stored_recipes`].
///
/// Written once and never again for a key type that gains a field: a build
/// that cannot load it with the keys below drops the caches in use. A new
/// container version takes a new file, one bundle of the same records.
const STORED_FILE: &[u8] = include_bytes!("fixtures/format-23.bin");

const VS_3_0: u32 = 0xFFFE_0300;
const PS_2_0: u32 = 0xFFFF_0200;
const END: u32 = 0x0000_FFFF;

fn write_file(entries_per_chunk: &[Vec<CacheEntry>], bundle_last: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    write_header(&mut buf);
    let last_idx = entries_per_chunk.len().saturating_sub(1);
    for (i, group) in entries_per_chunk.iter().enumerate() {
        let as_bundle = bundle_last && i == last_idx;
        if as_bundle {
            write_bundle(&mut buf, group, &[]);
        } else {
            for entry in group {
                write_record(&mut buf, entry);
            }
        }
    }
    buf
}

/// Count the occurrences of the file magic in `bytes`.
///
/// A file carrying its header once has exactly one; a duplicate creation
/// leaves a second run of the magic further in.
fn magic_count(bytes: &[u8]) -> usize {
    bytes
        .windows(SHADER_CACHE_MAGIC.len())
        .filter(|w| **w == SHADER_CACHE_MAGIC)
        .count()
}

/// An empty directory under the system temp root, unique to this process and this call.
fn scratch_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "mtld3d-shader-cache-{tag}-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Append one record to the cache file at `path`, creating the file when absent.
fn append_one(path: &std::path::Path, entry: &CacheEntry) {
    let writer = CacheWriter::open(path).expect("open cache writer");
    writer.append_shader(entry).expect("append record");
}

fn read_shaders(bytes: &[u8]) -> (Vec<CacheEntry>, bool) {
    let records = read_records(bytes);
    assert!(records.pipelines.is_empty());
    (records.shaders, records.needs_compaction)
}

/// A vertex shader record whose variant is `clip_plane_count`.
fn vertex_entry(clip_plane_count: u8) -> CacheEntry {
    CacheEntry::new(ShaderInput::Vertex {
        program: Arc::from([VS_3_0, END]),
        provided_input_mask: 0xA55A,
        clip_plane_count,
        sampler_kinds: VsSamplerKinds {
            volume_mask: 1,
            cube_mask: 2,
            lod_table: true,
        },
    })
    .expect("a vertex program")
}

/// A pixel shader record whose variant is `mask`.
fn pixel_entry(mask: u16) -> CacheEntry {
    CacheEntry::new(ShaderInput::Pixel {
        program: Arc::from([PS_2_0, END]),
        variant: VariantKey {
            depth_sampler_mask: mask,
            flags: VariantFlags::FLAT_SHADE,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a pixel program")
}

fn fixed_vertex_entry() -> CacheEntry {
    let mut key = FieldReader::read_all(&[], read_fixed_vertex).expect("a default key");
    key.clip_plane_count = 2;
    CacheEntry::new(ShaderInput::FixedVertex(key)).expect("a fixed-function key")
}

fn fixed_pixel_entry() -> CacheEntry {
    let mut key = FieldReader::read_all(&[], read_fixed_pixel).expect("a default key");
    key.specular_add = true;
    CacheEntry::new(ShaderInput::FixedPixel {
        key,
        variant: VariantKey {
            alpha_func: 5,
            ..VariantKey::DEFAULT
        },
    })
    .expect("a fixed-function key")
}

fn sample_entries() -> Vec<CacheEntry> {
    vec![vertex_entry(3), fixed_pixel_entry(), pixel_entry(7)]
}

fn recipe_of(vs: &CacheEntry, ps: &CacheEntry, vdecl_hash: u64) -> PipelineRecipe {
    let mut stream_layouts = [StreamLayout::UNUSED; MAX_STREAMS as usize];
    stream_layouts[0] = StreamLayout {
        stride: 12,
        step: VertexStepFunction::PerVertex,
        step_rate: 1,
    };
    let snapshot = PipelineSnapshot {
        vs_fn: MetalHandle::NULL,
        ps_fn: MetalHandle::NULL,
        vdecl_hash,
        stream_layouts,
        color_format: PixelFormat::Bgra8Unorm,
        attach: PipelineAttachFlags::HAS_COLOR_OUTPUT | PipelineAttachFlags::COLOR_HAS_ALPHA,
        rs: PipelineRsBits {
            color_write_mask: 0x0F,
            ..PipelineRsBits::default()
        },
        extra: ExtraColorAttachments::NONE,
        ps_color_out_mask: 1,
        sample_count: 1,
    };
    PipelineRecipe::from_snapshot(
        vs.reference(),
        ps.reference(),
        &snapshot,
        &[VertexAttrDesc {
            attr_index: 0,
            buffer_index: 0,
            offset: 0,
            format: VertexFormat::Float3,
        }],
    )
}

fn sample_recipe() -> PipelineRecipe {
    let entries = sample_entries();
    recipe_of(&entries[0], &entries[2], 0x1234)
}

/// One file image of shader and pipeline records, as single chunks or as one bundle.
fn write_records(shaders: &[CacheEntry], pipelines: &[PipelineRecipe], bundle: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    write_header(&mut buf);
    if bundle {
        write_bundle(&mut buf, shaders, pipelines);
    } else {
        for entry in shaders {
            write_record(&mut buf, entry);
        }
        for recipe in pipelines {
            write_pipeline_record(&mut buf, recipe);
        }
    }
    buf
}

/// Append `payload` as a single chunk of `kind` with a valid checksum.
fn push_payload(buf: &mut Vec<u8>, kind: u8, key: u64, payload: &[u8]) {
    let frame = zstd::encode_all(payload, ZSTD_APPEND_LEVEL).expect("compress a payload");
    push_chunk(buf, kind, key, &frame);
}

/// `entry` as a build stores it whose key type has one more field, not at its default.
fn newer_payload(entry: &CacheEntry) -> Vec<u8> {
    let mut payload = Vec::new();
    entry.encode(&mut payload);
    payload.extend_from_slice(&[200, 1, 0, 0, 0, 1]);
    payload
}

#[test]
fn single_chunk_round_trip() {
    let entries = sample_entries();
    let buf = write_file(std::slice::from_ref(&entries), false);
    assert_eq!(read_header(&buf), Ok(CacheHeader::CURRENT));
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, entries);
    // Singles only, no Bundle ⇒ compact next launch.
    assert!(needs_compaction);
}

#[test]
fn bundle_chunk_round_trip_is_optimal() {
    let entries = sample_entries();
    let buf = write_file(std::slice::from_ref(&entries), true);
    assert_eq!(read_header(&buf), Ok(CacheHeader::CURRENT));
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, entries);
    // Exactly one Bundle, no dupes, EOF clean ⇒ optimal.
    assert!(!needs_compaction);
    // First chunk byte after the file header is the Bundle discriminator.
    assert_eq!(buf[HEADER_LEN], RECORD_KIND_BUNDLE);
}

#[test]
fn pipeline_recipe_round_trips_with_stable_shader_refs() {
    let entries = sample_entries();
    let recipe = sample_recipe();
    let mut buf = Vec::new();
    write_header(&mut buf);
    write_bundle(&mut buf, &entries, std::slice::from_ref(&recipe));
    let records = read_records(&buf);
    assert_eq!(records.shaders, entries);
    assert!(records.pipelines == vec![recipe]);
    assert!(!records.needs_compaction);
}

#[test]
fn pipeline_recipe_without_both_shader_records_is_dropped() {
    let entries = sample_entries();
    let recipe = sample_recipe();
    let mut buf = Vec::new();
    write_header(&mut buf);
    write_bundle(&mut buf, &entries[..1], std::slice::from_ref(&recipe));
    let records = read_records(&buf);
    assert!(records.pipelines.is_empty());
    assert!(records.needs_compaction);
}

#[test]
fn load_repairs_a_torn_tail_before_another_writer_appends() {
    let dir = scratch_dir("load-repair");
    let path = dir.join("mtld3d_shaders.bin");
    let entries = sample_entries();
    let mut bytes = write_file(std::slice::from_ref(&entries), false);
    bytes.truncate(bytes.len() - 5);
    std::fs::write(&path, bytes).expect("write torn cache");

    let CacheLoad::Current(records) = load(&path).expect("load torn cache") else {
        panic!("torn cache lost its valid header");
    };
    assert_eq!(records.shaders, entries[..2]);
    // A live encoder can write while another device compiles its startup
    // snapshot. Its records must remain reachable by the later compactor.
    append_one(&path, &entries[2]);
    compact(&path).expect("compact repaired cache");
    let records = read_records(&std::fs::read(&path).expect("read repaired cache"));
    assert_eq!(records.shaders, entries);
    assert!(!records.needs_compaction);
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn every_kind_of_record_loads_from_both_chunk_shapes() {
    let mut entries: Vec<CacheEntry> = [0xFFFE_0101, 0xFFFE_0200, VS_3_0]
        .map(|header| ShaderInput::Vertex {
            program: Arc::from([header, END]),
            provided_input_mask: 1,
            clip_plane_count: 0,
            sampler_kinds: VsSamplerKinds::default(),
        })
        .into_iter()
        .chain(
            [0xFFFF_0104, PS_2_0, 0xFFFF_0300].map(|header| ShaderInput::Pixel {
                program: Arc::from([header, END]),
                variant: VariantKey::DEFAULT,
            }),
        )
        .map(|input| CacheEntry::new(input).expect("a program of its stage"))
        .collect();
    entries.extend([fixed_vertex_entry(), fixed_pixel_entry()]);
    let kinds: Vec<u8> = entries.iter().map(|entry| entry.kind() as u8).collect();
    assert_eq!(kinds, [2, 4, 6, 3, 5, 7, 0, 1], "the bytes of the kinds");
    for bundle in [false, true] {
        let (read, _) = read_shaders(&write_records(&entries, &[], bundle));
        assert_eq!(read, entries);
    }
}

#[test]
fn duplicate_recipes_share_shader_records_after_compaction() {
    let dir = scratch_dir("recipe-dedup");
    let path = dir.join("mtld3d_shaders.bin");
    let entries = sample_entries();
    let writer = CacheWriter::open(&path).expect("open writer");
    for entry in &entries {
        writer.append_shader(entry).expect("append shader");
        writer
            .append_shader(entry)
            .expect("append duplicate shader");
    }
    let first = sample_recipe();
    let second = recipe_of(&entries[0], &entries[2], 0x5678);
    for recipe in [&first, &second, &first] {
        writer.append_pipeline(recipe).expect("append recipe");
    }
    compact(&path).expect("compact recipes");
    let records = read_records(&std::fs::read(&path).expect("read compacted recipes"));
    assert_eq!(records.shaders, entries);
    assert!(records.pipelines == [first, second]);
    assert!(!records.needs_compaction);
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn mixed_bundle_plus_singles_round_trip() {
    let bundled = sample_entries();
    let later = pixel_entry(8);
    let mut buf = write_file(std::slice::from_ref(&bundled), true);
    write_record(&mut buf, &later);
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, [bundled, vec![later]].concat());
    // Bundle + singles ⇒ not optimal.
    assert!(needs_compaction);
}

#[test]
fn torn_trailing_chunk_dropped_and_flags_compaction() {
    let entries = sample_entries();
    let mut buf = write_file(std::slice::from_ref(&entries), false);
    assert_eq!(read_records(&buf).valid_len(), buf.len(), "an intact file");
    // Truncate mid-frame of the final chunk.
    buf.truncate(buf.len() - 5);
    let (read, needs_compaction) = read_shaders(&buf);
    // Dropped the torn last chunk.
    assert_eq!(read.len(), entries.len() - 1);
    assert!(needs_compaction);
    assert!(
        read_records(&buf).valid_len() < buf.len(),
        "the valid prefix ends before the torn chunk"
    );
}

#[test]
fn corrupt_chunk_header_caught_by_xxh3() {
    let entries = [1, 2, 3].map(pixel_entry);
    let mut buf = write_records(&entries[..1], &[], false);
    let after_first = buf.len();
    write_record(&mut buf, &entries[1]);
    // Without the checksum a flipped bit in `frame_len` would shift every
    // chunk after this one.
    buf[after_first + 12] ^= 0x01;
    write_record(&mut buf, &entries[2]);
    let (read, needs_compaction) = read_shaders(&buf);
    // The length cannot be trusted to skip by, so the good chunk behind is lost too.
    assert_eq!(read, entries[..1]);
    assert!(needs_compaction);
}

#[test]
fn corrupt_frame_body_caught_and_skipped() {
    let entries = [1, 2].map(pixel_entry);
    let mut buf = write_records(&entries[..1], &[], false);
    let bad_start = buf.len();
    write_record(&mut buf, &entries[1]);
    // A byte of the second chunk's compressed frame.
    buf[bad_start + CHUNK_HEADER_LEN + 2] ^= 0xFF;
    assert_eq!(read_shaders(&buf).0, entries[..1]);
}

#[test]
fn unknown_chunk_kind_skipped_via_frame_len() {
    let entry = pixel_entry(1);
    let mut payload = Vec::new();
    entry.encode(&mut payload);
    let mut buf = Vec::new();
    write_header(&mut buf);
    push_payload(&mut buf, 0x42, entry.key(), &payload);
    write_record(&mut buf, &entry);
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, [entry]);
    assert!(needs_compaction);
}

/// What a newer build stores costs this one the record and its recipes, not the file.
#[test]
fn a_record_with_an_unknown_tag_is_dropped_alone() {
    let entries = sample_entries();
    let newer = pixel_entry(9);
    let kept = sample_recipe();
    let lost = recipe_of(&entries[0], &newer, 0x1234);
    let payload = newer_payload(&newer);

    let mut singles = Vec::new();
    write_header(&mut singles);
    push_payload(&mut singles, newer.kind() as u8, newer.key(), &payload);
    for entry in &entries {
        write_record(&mut singles, entry);
    }
    write_pipeline_record(&mut singles, &lost);
    write_pipeline_record(&mut singles, &kept);

    let mut plain = vec![newer.kind() as u8, 0, 0, 0];
    plain.extend_from_slice(&newer.key().to_le_bytes());
    plain.extend_from_slice(
        &u32::try_from(payload.len())
            .expect("a short payload")
            .to_le_bytes(),
    );
    plain.extend_from_slice(&payload);
    let rest = write_records(&entries, &[lost, sample_recipe()], true);
    plain.extend(
        zstd::decode_all(&rest[HEADER_LEN + CHUNK_HEADER_LEN..]).expect("the bundle of the rest"),
    );
    let mut bundle = Vec::new();
    write_header(&mut bundle);
    push_payload(&mut bundle, RECORD_KIND_BUNDLE, 0, &plain);

    for bytes in [singles, bundle] {
        let records = read_records(&bytes);
        assert_eq!(records.shaders, entries);
        assert!(records.pipelines == [sample_recipe()]);
        assert!(records.needs_compaction);
    }
}

#[test]
fn a_record_under_another_key_or_kind_is_dropped() {
    let entry = vertex_entry(1);
    let mut payload = Vec::new();
    entry.encode(&mut payload);
    for (kind, key) in [
        (entry.kind(), entry.key() ^ 1),
        (CachedKind::Sm2Vs, entry.key()),
        (CachedKind::Sm3Ps, entry.key()),
        (CachedKind::FfVs, entry.key()),
    ] {
        let mut buf = Vec::new();
        write_header(&mut buf);
        push_payload(&mut buf, kind as u8, key, &payload);
        assert_eq!(read_shaders(&buf), (Vec::new(), true), "{kind:?} {key:x}");
    }
    let recipe = sample_recipe();
    let mut payload = Vec::new();
    recipe.encode(&mut payload);
    let mut buf = write_records(&sample_entries(), &[], false);
    push_payload(
        &mut buf,
        RECORD_KIND_PIPELINE,
        recipe.disk_key() ^ 1,
        &payload,
    );
    assert!(read_records(&buf).pipelines.is_empty());
}

#[test]
fn a_torn_record_or_program_is_refused() {
    let entry = vertex_entry(1);
    let mut payload = Vec::new();
    entry.encode(&mut payload);
    assert_eq!(
        CacheEntry::decode(entry.kind(), &payload).as_ref(),
        Some(&entry)
    );
    for length in 0..payload.len() {
        // A record cut between two fields reads with their defaults, under another key.
        let cut = CacheEntry::decode(entry.kind(), &payload[..length]);
        assert!(cut.is_none_or(|cut| cut.key() != entry.key()), "{length}");
    }
    let ShaderInput::Vertex {
        program: tokens, ..
    } = entry.input()
    else {
        panic!("a vertex shader");
    };
    let mut bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let record = |bytes: &[u8]| {
        let mut record = Vec::new();
        FieldWriter::new(&mut record).payload(1, |out| out.extend_from_slice(bytes));
        CacheEntry::decode(entry.kind(), &record)
    };
    assert!(record(&bytes).is_some());
    bytes.push(0);
    assert!(record(&bytes).is_none(), "part of a token");
    let program = |tokens: &[u32]| {
        CacheEntry::new(ShaderInput::Vertex {
            program: Arc::from(tokens),
            provided_input_mask: 0,
            clip_plane_count: 0,
            sampler_kinds: VsSamplerKinds::default(),
        })
    };
    assert!(program(&[VS_3_0, END]).is_some());
    assert!(program(&[]).is_none(), "no program");
    assert!(program(&[VS_3_0, 0]).is_none(), "no END token");
    assert!(program(&[PS_2_0, END]).is_none(), "another stage");
    assert!(program(&[0xFFFE_0400, END]).is_none(), "no such model");
}

/// Shader creation and parsing identify END by its low opcode bits.
#[test]
fn a_program_is_stored_under_every_end_token_the_parser_accepts() {
    for end in [END, 0x0100_FFFF, 0x8000_FFFF] {
        let entry = CacheEntry::new(ShaderInput::Pixel {
            program: Arc::from([PS_2_0, end]),
            variant: VariantKey::DEFAULT,
        })
        .expect("an accepted END");
        ShaderInput::parse(entry.input()).expect("the parser accepts it too");
        let (read, _) = read_shaders(&write_records(std::slice::from_ref(&entry), &[], true));
        assert_eq!(read, [entry]);
    }
}

/// A program one build cannot parse may be one the next can.
#[test]
fn a_program_the_parser_refuses_stays_in_the_file() {
    let entry = CacheEntry::new(ShaderInput::Vertex {
        program: Arc::from([VS_3_0, 0x0000_DEAD, END]),
        provided_input_mask: 1,
        clip_plane_count: 0,
        sampler_kinds: VsSamplerKinds::default(),
    })
    .expect("a framed program");
    assert!(ShaderInput::parse(entry.input()).is_err());
    let bytes = write_records(std::slice::from_ref(&entry), &[], true);
    assert_eq!(read_shaders(&bytes), (vec![entry], false));
}

#[test]
fn duplicate_keys_flag_compaction() {
    let entry = pixel_entry(5);
    let buf = write_file(&[vec![entry.clone(), entry.clone()]], true);
    assert_eq!(read_shaders(&buf), (vec![entry], true));
}

#[test]
fn empty_file_with_just_header_is_compacted() {
    let mut buf = Vec::new();
    write_header(&mut buf);
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, [] as [CacheEntry; 0]);
    assert!(needs_compaction);
}

#[test]
fn read_header_rejects_wrong_magic() {
    let bytes = b"GARBAGE!\x01\x00\x00\x00\x00\x00\x00\x00";
    assert_eq!(read_header(bytes), Err(CacheReadError::WrongMagic));
}

#[test]
fn read_header_rejects_short_input() {
    let bytes = b"MTLD3DSH";
    assert_eq!(read_header(bytes), Err(CacheReadError::WrongMagic));
}

#[test]
fn read_header_returns_the_version() {
    let mut buf = Vec::new();
    buf.extend_from_slice(&SHADER_CACHE_MAGIC);
    buf.extend_from_slice(&99u32.to_le_bytes());
    assert_eq!(read_header(&buf), Ok(CacheHeader { format_version: 99 }));
}

#[test]
fn stray_file_header_mid_file_is_skipped() {
    let entries = sample_entries();
    let mut buf = Vec::new();
    write_header(&mut buf);
    write_record(&mut buf, &entries[0]);
    // A second creation's header, landing where a chunk header belongs.
    write_header(&mut buf);
    write_record(&mut buf, &entries[1]);
    let (read, needs_compaction) = read_shaders(&buf);
    assert_eq!(read, vec![entries[0].clone(), entries[1].clone()]);
    // The stray header is a reason to rewrite the file dense.
    assert!(needs_compaction);
}

#[test]
fn open_for_append_writes_one_header_across_writers() {
    let dir = scratch_dir("append");
    let path = dir.join("mtld3d_shaders.bin");
    let entries = sample_entries();
    for entry in &entries {
        append_one(&path, entry);
    }
    let bytes = std::fs::read(&path).expect("read cache file");
    assert_eq!(magic_count(&bytes), 1);
    assert_eq!(read_header(&bytes), Ok(CacheHeader::CURRENT));
    let (read, _) = read_shaders(&bytes);
    assert_eq!(read, entries);
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn concurrent_open_for_append_writes_one_header() {
    const WRITERS: u16 = 8;

    let dir = scratch_dir("race");
    let path = dir.join("mtld3d_shaders.bin");
    // Every writer reaches the cold cache in the same instant, which is what a
    // set of devices whose first miss-compiles coincide does.
    let start = std::sync::Barrier::new(usize::from(WRITERS));
    std::thread::scope(|scope| {
        for key in 0..WRITERS {
            let path = path.as_path();
            let start = &start;
            scope.spawn(move || {
                start.wait();
                append_one(path, &pixel_entry(key));
            });
        }
    });
    let bytes = std::fs::read(&path).expect("read cache file");
    assert_eq!(magic_count(&bytes), 1);
    assert_eq!(read_header(&bytes), Ok(CacheHeader::CURRENT));
    let (read, _) = read_shaders(&bytes);
    assert_eq!(read.len(), usize::from(WRITERS));
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn compact_renames_one_dense_file_into_place() {
    let dir = scratch_dir("bundle");
    let path = dir.join("mtld3d_shaders.bin");
    let entries = sample_entries();
    for entry in &entries {
        append_one(&path, entry);
    }
    let (_, len) = compact(&path)
        .expect("compact cache")
        .expect("cache needed compaction");
    let bytes = std::fs::read(&path).expect("read cache file");
    assert_eq!(bytes.len(), len);
    assert_eq!(magic_count(&bytes), 1);
    let (read, needs_compaction) = read_shaders(&bytes);
    assert_eq!(read, entries);
    assert!(!needs_compaction);
    // The temporary is renamed rather than left beside the cache file.
    let leftovers = std::fs::read_dir(&dir).expect("list scratch dir").count();
    assert_eq!(leftovers, 2);
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn append_and_compaction_race_does_not_lose_records() {
    const ROUNDS: u16 = 16;

    let dir = scratch_dir("compact-race");
    let path = dir.join("mtld3d_shaders.bin");
    append_one(&path, &vertex_entry(0));
    for round in 0..ROUNDS {
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let cache_path = path.as_path();
            let barrier = &start;
            scope.spawn(move || {
                barrier.wait();
                compact(cache_path).expect("compact raced cache");
            });
            scope.spawn(move || {
                barrier.wait();
                append_one(cache_path, &pixel_entry(round));
            });
        });
    }
    let bytes = std::fs::read(&path).expect("read raced cache");
    let records = read_records(&bytes);
    assert_eq!(records.shaders.len(), usize::from(ROUNDS) + 1);
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn concurrent_loaders_and_writers_observe_valid_records() {
    const WRITERS: u16 = 2;
    const ROUNDS: u16 = 32;

    let dir = scratch_dir("load-write-race");
    let path = dir.join("mtld3d_shaders.bin");
    append_one(&path, &vertex_entry(0));
    let start = std::sync::Barrier::new(usize::from(WRITERS) + 1);
    std::thread::scope(|scope| {
        for writer in 0..WRITERS {
            let cache_path = path.as_path();
            let barrier = &start;
            scope.spawn(move || {
                barrier.wait();
                for round in 0..ROUNDS {
                    append_one(cache_path, &pixel_entry(writer * ROUNDS + round));
                }
            });
        }
        let cache_path = path.as_path();
        let barrier = &start;
        scope.spawn(move || {
            barrier.wait();
            for _ in 0..ROUNDS {
                let CacheLoad::Current(records) = load(cache_path).expect("load raced cache")
                else {
                    panic!("raced cache stopped being current");
                };
                assert_ne!(records.shaders, [] as [CacheEntry; 0]);
            }
        });
    });
    let CacheLoad::Current(records) = load(&path).expect("load completed cache") else {
        panic!("completed cache stopped being current");
    };
    assert_eq!(records.shaders.len(), usize::from(WRITERS * ROUNDS + 1));
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn load_invalidates_stale_versions_under_lock() {
    let dir = scratch_dir("stale");
    let path = dir.join("mtld3d_shaders.bin");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&SHADER_CACHE_MAGIC);
    bytes.extend_from_slice(&(CACHE_FORMAT_VERSION - 1).to_le_bytes());
    std::fs::write(&path, bytes).expect("write stale cache");
    assert!(matches!(
        load(&path).expect("load stale cache"),
        CacheLoad::InvalidatedVersion(_)
    ));
    assert!(!path.exists());
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn inventory_counts_stored_records() {
    let entries = sample_entries();
    let mixed = recipe_of(&entries[0], &entries[1], 0x1234);
    let stats = read_stats(&write_records(&entries, &[mixed], true)).expect("a valid file");
    assert_eq!(
        (stats.shaders, stats.ff_shaders, stats.pipelines),
        (3, 1, 1)
    );
    assert!(!stats.needs_compaction);
}

#[test]
fn inventory_rejects_checksum_version_and_payload_damage() {
    let original = write_file(&[sample_entries()], true);
    let mut damaged = original.clone();
    damaged[HEADER_LEN + 16] ^= 1;
    assert!(read_stats(&damaged).is_err());
    let mut format = original.clone();
    format[8] ^= 1;
    assert!(read_stats(&format).is_err());
    assert!(read_stats(&original[..original.len() - 1]).is_err());

    let mut malformed = Vec::new();
    write_header(&mut malformed);
    push_payload(&mut malformed, RECORD_KIND_BUNDLE, 0, &[0xff]);
    assert!(read_stats(&malformed).is_err());
}

#[test]
fn read_inventory_returns_every_record() {
    let entries = sample_entries();
    for bundle in [false, true] {
        let bytes = write_records(&entries, &[sample_recipe()], bundle);
        let inventory = read_inventory(&bytes).expect("current header");
        assert!(inventory.intact);
        assert_eq!(inventory.records.shaders, entries);
        assert!(inventory.records.pipelines == [sample_recipe()]);
    }
}

#[test]
fn read_inventory_reports_damage_without_refusing_the_records_before_it() {
    let bytes = write_file(&[sample_entries()], false);
    let inventory = read_inventory(&bytes[..bytes.len() - 1]).expect("current header");
    assert!(!inventory.intact);
    assert_eq!(inventory.records.shaders, sample_entries()[..2]);
}

#[test]
fn read_inventory_rejects_a_foreign_header_with_the_version_found() {
    let original = write_file(&[sample_entries()], true);
    let mut format = original.clone();
    format[8..12].copy_from_slice(&(CACHE_FORMAT_VERSION + 1).to_le_bytes());
    match read_inventory(&format) {
        Err(InventoryError::Incompatible(found)) => assert_eq!(
            found,
            CacheHeader {
                format_version: CACHE_FORMAT_VERSION + 1,
            }
        ),
        Err(error) => panic!("wrong error: {error}"),
        Ok(_) => panic!("a foreign header must not be read"),
    }
    let mut magic = original;
    magic[0] ^= 1;
    assert!(matches!(
        read_inventory(&magic),
        Err(InventoryError::WrongMagic)
    ));
    assert!(matches!(
        read_inventory(&magic[..HEADER_LEN - 1]),
        Err(InventoryError::WrongMagic)
    ));
}

#[test]
fn read_inventory_file_leaves_a_torn_or_foreign_file_untouched() {
    let dir = scratch_dir("inventory-read-only");
    let path = dir.join("mtld3d_shaders.bin");
    let torn = write_file(&[sample_entries(), sample_entries()], false);
    let torn = &torn[..torn.len() - 1];
    let mut foreign = write_file(&[sample_entries()], true);
    foreign[8] ^= 1;
    for bytes in [torn, foreign.as_slice()] {
        std::fs::write(&path, bytes).expect("write fixture");
        let _ = read_inventory_file(&path);
        assert_eq!(std::fs::read(&path).expect("file still there"), bytes);
        assert!(!lock_path(&path).exists(), "no sidecar lock is created");
    }
    assert!(matches!(
        read_inventory_file(&dir.join("absent.bin")),
        Err(InventoryError::Io(_))
    ));
    std::fs::remove_dir_all(&dir).expect("remove scratch dir");
}

/// The programs in the stored file, written for this test.
///
/// A vertex shader that passes position and a coordinate on, and a pixel
/// shader that samples a texture with it.
const STORED_VS: [u32; 15] = [
    0xFFFE_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_001F,
    0x8000_0005,
    0x900F_0001,
    0x0200_0001,
    0xC00F_0000,
    0x90E4_0000,
    0x0200_0001,
    0xE00F_0000,
    0x90E4_0001,
    0x0000_0000,
    END,
];
const STORED_PS: [u32; 15] = [
    PS_2_0,
    0x0200_001F,
    0x8000_0000,
    0xB00F_0000,
    0x0200_001F,
    0x9000_0000,
    0xA00F_0800,
    0x0300_0042,
    0x800F_0000,
    0xB0E4_0000,
    0xA0E4_0800,
    0x0200_0001,
    0x800F_0800,
    0x80E4_0000,
    END,
];

fn stored_shaders() -> Vec<CacheEntry> {
    let vertex = |clip_plane_count| ShaderInput::Vertex {
        program: Arc::from(STORED_VS),
        provided_input_mask: 0b11,
        clip_plane_count,
        sampler_kinds: VsSamplerKinds::default(),
    };
    let pixel = |variant| ShaderInput::Pixel {
        program: Arc::from(STORED_PS),
        variant,
    };
    let plain = VariantKey {
        color_out_mask: 0x0F,
        ..VariantKey::DEFAULT
    };
    let tested = VariantKey {
        alpha_func: 5,
        fog_mode: 3,
        flags: VariantFlags::SRGB_WRITE,
        ..plain
    };
    let mut shaders: Vec<CacheEntry> = [vertex(0), vertex(2), pixel(plain), pixel(tested)]
        .into_iter()
        .map(|input| CacheEntry::new(input).expect("a program of its stage"))
        .collect();
    let mut vertex = FieldReader::read_all(&[], read_fixed_vertex).expect("a default key");
    vertex.flags = FfVsFlags::HAS_NORMAL | FfVsFlags::LIGHTING_ENABLED;
    vertex.input_tex_coord_count = 1;
    vertex.tex_coord_count = 1;
    vertex.light_active_mask = 0b11;
    vertex.light_directional_mask = 0b01;
    vertex.tex_coord_dims[0] = 2;
    let mut pixel = FieldReader::read_all(&[], read_fixed_pixel).expect("a default key");
    pixel.stages[0] = FfStage {
        color_op: 4,
        color_arg1: 2,
        color_arg2: 0,
        alpha_op: 2,
        alpha_arg1: 2,
        alpha_arg2: 1,
        flags: FfStageFlags::HAS_TEXTURE,
    };
    pixel.specular_add = true;
    let fixed = [
        ShaderInput::FixedVertex(vertex),
        ShaderInput::FixedPixel {
            key: pixel,
            variant: tested,
        },
    ];
    shaders.extend(fixed.map(|input| CacheEntry::new(input).expect("a fixed-function key")));
    shaders
}

fn stored_recipes() -> Vec<PipelineRecipe> {
    let shaders = stored_shaders();
    vec![
        recipe_of(&shaders[0], &shaders[2], 0x11),
        recipe_of(&shaders[1], &shaders[3], 0x22),
        recipe_of(&shaders[4], &shaders[5], 0x33),
    ]
}

/// The keys are numbers here, so a change that moves one cannot pass by moving both sides.
#[test]
fn the_stored_file_loads_with_its_keys() {
    assert!(
        read_header(STORED_FILE).is_ok_and(|header| header == CacheHeader::CURRENT),
        "a launch wipes a file of another version"
    );
    let records = read_records(STORED_FILE);
    assert!(!records.needs_compaction);
    assert_eq!(records.shaders, stored_shaders());
    assert!(records.pipelines == stored_recipes());
    let shader_keys: Vec<u64> = records.shaders.iter().map(CacheEntry::key).collect();
    assert_eq!(
        shader_keys,
        [
            0x0f36_80ae_845d_b5c1,
            0x154e_33ff_6b51_9d16,
            0xffa3_0795_9db3_2105,
            0xf8ce_b05b_0fac_d993,
            0xc965_a7d9_8dcc_a3b9,
            0x4977_e5a5_56fa_9848,
        ]
    );
    let recipe_keys: Vec<u64> = records
        .pipelines
        .iter()
        .map(PipelineRecipe::disk_key)
        .collect();
    assert_eq!(
        recipe_keys,
        [
            0x7e6d_4936_c541_faf7,
            0x293c_ff07_b9d1_b9b0,
            0xca7a_7bc0_8914_3634,
        ]
    );
}

/// The file names no language: what it holds is emitted in either.
/// Every stored pixel shader is one for a single sample per pixel, the only kind of its time.
///
/// Beside it the file takes the variant for several samples, under a key of its own.
#[test]
fn the_stored_file_takes_variants_for_several_samples() {
    let records = read_records(STORED_FILE);
    let mut added = Vec::new();
    for entry in &records.shaders {
        let several = match entry.input().with_program(Arc::clone) {
            ShaderInput::Pixel { program, variant } => ShaderInput::Pixel {
                program,
                variant: several_samples(variant),
            },
            ShaderInput::FixedPixel { key, variant } => ShaderInput::FixedPixel {
                key,
                variant: several_samples(variant),
            },
            ShaderInput::Vertex { .. } | ShaderInput::FixedVertex(_) => continue,
        };
        let several = CacheEntry::new(several).expect("a stored shader");
        assert_ne!(several.key(), entry.key());
        added.push(several);
    }
    assert_eq!(added.len(), 3, "the pixel shaders of the file");
    let mut file = STORED_FILE.to_vec();
    for entry in &added {
        write_record(&mut file, entry);
    }
    let read = read_records(&file);
    assert_eq!(read.shaders, [records.shaders, added].concat());
}

fn several_samples(variant: VariantKey) -> VariantKey {
    assert_eq!(variant.multisampled, 0);
    VariantKey {
        multisampled: 1,
        ..variant
    }
}

#[test]
fn both_languages_emit_the_stored_file() {
    let mut air = Emitter::new();
    for entry in read_records(STORED_FILE).shaders {
        let input = ShaderInput::parse(entry.input()).expect("a program of the test");
        assert!(input.emit_msl().expect("MSL").contains("mtld3d_"));
        assert!(
            input
                .emit_air(&mut air)
                .expect("AIR")
                .bytes()
                .starts_with(b"MTLB")
        );
    }
}
