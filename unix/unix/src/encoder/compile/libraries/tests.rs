use mtld3d_core::{
    draw_data::ShaderSourceFlags,
    dxso::{FfStage, FfVsFlags, VariantFlags},
};

use super::*;

fn handles(value: u64) -> StageLibHandles {
    // SAFETY: opaque test values; the index and memo only copy and compare handles.
    let library = unsafe { MetalHandle::new(value) };
    // SAFETY: as above.
    let func = unsafe { MetalHandle::new(value + 1) };
    StageLibHandles { library, func }
}

const fn raw_pair((vs, ps): (StageLibHandles, StageLibHandles)) -> (u64, u64) {
    (vs.library.raw(), ps.library.raw())
}

const fn programmable_vs(id: u64) -> ProgrammableVsSource {
    ProgrammableVsSource {
        vs_id: ProgramId::from_shader_reply(id),
        max_const_used: 0,
        provided_input_mask: 1,
        flags: ShaderSourceFlags::empty(),
        clip_plane_count: 0,
        sampler_kinds: VsSamplerKinds {
            volume_mask: 0,
            cube_mask: 0,
            lod_table: false,
        },
        reserved: [0; 7],
    }
}

/// `source` keyed as a draw that binds the vertex LOD table keys it.
const fn with_lod_table(source: &ProgrammableVsSource) -> ProgrammableVsSource {
    source.with_sampler_kinds(VsSamplerKinds {
        lod_table: true,
        ..source.sampler_kinds
    })
}

const fn programmable_ps(id: u64) -> ProgrammablePsSource {
    ProgrammablePsSource {
        ps_id: ProgramId::from_shader_reply(id),
        max_const_used: 0,
        flags: ShaderSourceFlags::empty(),
        color_out_mask: 1,
        reserved: [0; 4],
    }
}

fn fixed_vs(fog_mode: u8) -> FixedVsSource {
    FixedVsSource {
        key: FfVsKey {
            reserved: 0,
            flags: FfVsFlags::HAS_NORMAL,
            input_tex_coord_count: 1,
            tex_coord_count: 1,
            light_active_mask: 0,
            light_directional_mask: 0,
            light_spot_mask: 0,
            diffuse_source: 0,
            ambient_source: 0,
            specular_source: 0,
            emissive_source: 0,
            fog_mode,
            tci: [0; 8],
            tex_coord_dims: [2; 8],
            tt_flags: [0; 8],
            vertex_blend_count: 0,
            declared_weights_count: 0,
            clip_plane_count: 0,
            passthrough: [0; 8],
        },
        max_row_count: 8,
        reserved: [0; 6],
    }
}

fn fixed_ps(specular_add: bool) -> FixedPsSource {
    FixedPsSource {
        key: FfPsKey {
            stages: [FfStage::default(); 8],
            specular_add,
            tt_projected_mask: 0,
        },
        sampled_stage_mask: 1,
        constant_rows: 0,
        bump_env: false,
        limits_colors: false,
        reserved: [0; 1],
    }
}

fn variant(alpha_func: u8) -> VariantKey {
    VariantKey {
        alpha_func,
        ..VariantKey::default()
    }
}

/// The sources a draw keys by when its snapshot records are `vs` and `ps` as they stand.
fn as_sources<'a>(vs: VsSourceView<'a>, ps: PsSourceView<'a>) -> DrawSources<'a> {
    DrawSources {
        vs,
        ps,
        vs_record: vs_record(vs),
        ps_record: ps_record(ps),
    }
}

/// [`StageLibraries::lookup_ready`] for records that are their own sources.
trait LookupViews {
    /// The handles for `vs`, keyed from the snapshot record `vs_snapshot`, and `ps`.
    fn lookup_views(
        &mut self,
        vs: VsSourceView<'_>,
        vs_snapshot: VsSourceView<'_>,
        ps: PsSourceView<'_>,
        variant: VariantKey,
    ) -> Option<(StageLibHandles, StageLibHandles)>;
}

impl LookupViews for StageLibraries {
    fn lookup_views(
        &mut self,
        vs: VsSourceView<'_>,
        vs_snapshot: VsSourceView<'_>,
        ps: PsSourceView<'_>,
        variant: VariantKey,
    ) -> Option<(StageLibHandles, StageLibHandles)> {
        self.lookup_ready(&as_sources(vs_snapshot, ps), vs, variant)
    }
}

/// A programmable VS and PS whose libraries are both built.
fn built_pair(
    libraries: &mut StageLibraries,
    vs: &ProgrammableVsSource,
    ps: &ProgrammablePsSource,
) {
    libraries.record_vs(VsSourceView::Programmable(vs), Some(handles(10)));
    libraries.record_ps(
        PsSourceView::Programmable(ps),
        variant(0),
        Some(handles(20)),
    );
}

#[test]
fn repeated_records_answer_from_the_memo() {
    let mut libraries = StageLibraries::default();
    let vs = programmable_vs(1);
    let ps = programmable_ps(2);
    built_pair(&mut libraries, &vs, &ps);
    let (vs_view, ps_view) = (
        VsSourceView::Programmable(&vs),
        PsSourceView::Programmable(&ps),
    );
    assert_eq!(
        libraries.memo.vs_record, 0,
        "recording leaves the memo empty"
    );
    let first = libraries
        .lookup_views(vs_view, vs_view, ps_view, variant(0))
        .map(raw_pair);
    assert_eq!(first, Some((10, 20)));
    assert_eq!(libraries.memo.vs_record, vs_record(vs_view));
    assert_eq!(libraries.memo.ps_record, ps_record(ps_view));
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        first,
        "a draw naming the same records gets the same libraries"
    );
}

#[test]
fn a_rebound_shader_probes_the_index_for_its_own_record() {
    let mut libraries = StageLibraries::default();
    let first_vs = programmable_vs(1);
    let second_vs = programmable_vs(3);
    let ps = programmable_ps(2);
    built_pair(&mut libraries, &first_vs, &ps);
    libraries.record_vs(VsSourceView::Programmable(&second_vs), Some(handles(30)));
    let ps_view = PsSourceView::Programmable(&ps);
    for (vs, expected) in [(&first_vs, 10), (&second_vs, 30), (&first_vs, 10)] {
        assert_eq!(
            libraries
                .lookup_views(
                    VsSourceView::Programmable(vs),
                    VsSourceView::Programmable(vs),
                    ps_view,
                    variant(0)
                )
                .map(raw_pair),
            Some((expected, 20)),
            "each bound shader answers with its own library"
        );
    }
    // A snapshot that re-sends an unchanged shader puts an equal record at a
    // new address: the index answers for it, and the memo follows it.
    let resent = programmable_vs(1);
    let view = VsSourceView::Programmable(&resent);
    assert_eq!(
        libraries
            .lookup_views(view, view, ps_view, variant(0))
            .map(raw_pair),
        Some((10, 20))
    );
    assert_eq!(libraries.memo.vs_record, vs_record(view));
}

#[test]
fn a_changed_variant_probes_the_pixel_index() {
    let mut libraries = StageLibraries::default();
    let vs = programmable_vs(1);
    let ps = programmable_ps(2);
    built_pair(&mut libraries, &vs, &ps);
    let ps_view = PsSourceView::Programmable(&ps);
    libraries.record_ps(ps_view, variant(4), Some(handles(40)));
    let vs_view = VsSourceView::Programmable(&vs);
    for (key, expected) in [(variant(0), 20), (variant(4), 40), (variant(0), 20)] {
        assert_eq!(
            libraries
                .lookup_views(vs_view, vs_view, ps_view, key)
                .map(raw_pair),
            Some((10, expected)),
            "the pixel library follows the draw's variant on an unchanged record"
        );
    }
    let flagged = VariantKey {
        flags: VariantFlags::SRGB_WRITE,
        ..variant(0)
    };
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, flagged)
            .map(|_| ()),
        None,
        "a variant that was never built is no memo hit"
    );
}

#[test]
fn a_rebuild_or_an_adopted_library_replaces_the_memoised_handles() {
    let mut libraries = StageLibraries::default();
    let vs = programmable_vs(1);
    let ps = programmable_ps(2);
    built_pair(&mut libraries, &vs, &ps);
    let (vs_view, ps_view) = (
        VsSourceView::Programmable(&vs),
        PsSourceView::Programmable(&ps),
    );
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        Some((10, 20))
    );
    // A finished worker build lands under the owned key.
    libraries.record_programmable_vs(programmable_vs_key(&vs), Some(handles(50)));
    assert_eq!(
        libraries.memo.vs_record, 0,
        "an index write forgets the memo"
    );
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        Some((50, 20))
    );
    // A library bridged from the prewarmed cache lands under the draw's source.
    libraries.record_ps(ps_view, variant(0), Some(handles(60)));
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        Some((50, 60))
    );
    // A failed rebuild is an answer too: the draw goes to the slow path.
    libraries.record_programmable_ps(ps.ps_id, variant(0), None);
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(|_| ()),
        None
    );
    assert_eq!(libraries.memo.ps_record, 0, "a failure is never memoised");
}

#[test]
fn a_recycled_record_address_misses_after_the_packet_boundary() {
    let mut libraries = StageLibraries::default();
    let ps = programmable_ps(2);
    let mut vs = programmable_vs(1);
    let recycled = programmable_vs(7);
    built_pair(&mut libraries, &vs, &ps);
    libraries.record_vs(VsSourceView::Programmable(&recycled), Some(handles(70)));
    let ps_view = PsSourceView::Programmable(&ps);
    let address = vs_record(VsSourceView::Programmable(&vs));
    assert_eq!(
        libraries
            .lookup_views(
                VsSourceView::Programmable(&vs),
                VsSourceView::Programmable(&vs),
                ps_view,
                variant(0)
            )
            .map(raw_pair),
        Some((10, 20))
    );
    // The next packet writes another shader's record where this one was.
    libraries.begin_packet();
    vs.vs_id = recycled.vs_id;
    let view = VsSourceView::Programmable(&vs);
    assert_eq!(
        vs_record(view),
        address,
        "the new record reuses the address"
    );
    assert_eq!(
        libraries
            .lookup_views(view, view, ps_view, variant(0))
            .map(raw_pair),
        Some((70, 20)),
        "the recycled address answers for the record now stored there"
    );
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the VS library memo answers what the index holds")]
fn a_recycled_record_without_the_packet_boundary_trips_the_memo_check() {
    let mut libraries = StageLibraries::default();
    let ps = programmable_ps(2);
    let mut vs = programmable_vs(1);
    built_pair(&mut libraries, &vs, &ps);
    let ps_view = PsSourceView::Programmable(&ps);
    let _ = libraries.lookup_views(
        VsSourceView::Programmable(&vs),
        VsSourceView::Programmable(&vs),
        ps_view,
        variant(0),
    );
    vs.vs_id = ProgramId::from_shader_reply(9);
    let _ = libraries.lookup_views(
        VsSourceView::Programmable(&vs),
        VsSourceView::Programmable(&vs),
        ps_view,
        variant(0),
    );
}

#[test]
fn a_device_reset_forgets_the_memo_and_the_failures() {
    let mut libraries = StageLibraries::default();
    let vs = programmable_vs(1);
    let ps = programmable_ps(2);
    let failed = programmable_vs(8);
    built_pair(&mut libraries, &vs, &ps);
    libraries.record_vs(VsSourceView::Programmable(&failed), None);
    let (vs_view, ps_view) = (
        VsSourceView::Programmable(&vs),
        PsSourceView::Programmable(&ps),
    );
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        Some((10, 20))
    );
    libraries.forget_failures();
    assert_eq!((libraries.memo.vs_record, libraries.memo.ps_record), (0, 0));
    assert!(
        libraries
            .lookup_vs(VsSourceView::Programmable(&failed))
            .is_none(),
        "the failed key is built once more"
    );
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(raw_pair),
        Some((10, 20)),
        "built libraries survive the reset"
    );
    libraries.clear();
    assert_eq!((libraries.memo.vs_record, libraries.memo.ps_record), (0, 0));
    assert_eq!(
        libraries
            .lookup_views(vs_view, vs_view, ps_view, variant(0))
            .map(|_| ()),
        None
    );
}

#[test]
fn fixed_function_records_are_tagged_and_keyed_by_content() {
    let mut libraries = StageLibraries::default();
    let vs = fixed_vs(0);
    let fogged = fixed_vs(3);
    let ps = fixed_ps(false);
    libraries.record_ff_vs(vs.key.clone(), Some(handles(80)));
    libraries.record_vs(VsSourceView::FixedFunction(&fogged), Some(handles(82)));
    libraries.record_ff_ps(ps.key.clone(), variant(0), Some(handles(90)));
    let ps_view = PsSourceView::FixedFunction(&ps);
    let view = VsSourceView::FixedFunction(&vs);
    assert_eq!(
        vs_record(view) & 1,
        1,
        "fixed-function records carry the tag bit"
    );
    assert_eq!(ps_record(ps_view) & 1, 1);
    for (source, expected) in [(&vs, 80), (&fogged, 82), (&vs, 80)] {
        assert_eq!(
            libraries
                .lookup_views(
                    VsSourceView::FixedFunction(source),
                    VsSourceView::FixedFunction(source),
                    ps_view,
                    variant(0)
                )
                .map(raw_pair),
            Some((expected, 90))
        );
    }
    let specular = fixed_ps(true);
    assert_eq!(
        libraries
            .lookup_views(
                view,
                view,
                PsSourceView::FixedFunction(&specular),
                variant(0)
            )
            .map(|_| ()),
        None,
        "an unbuilt fixed-function pixel key goes to the slow path"
    );
}

#[test]
fn every_variant_field_reaches_the_compared_words() {
    let base = VariantKey::default();
    let changed: [VariantKey; 17] = [
        VariantKey {
            alpha_func: 1,
            ..base
        },
        VariantKey {
            fog_table_mode: 1,
            ..base
        },
        VariantKey {
            linked_input_mask: 1,
            ..base
        },
        VariantKey {
            depth_sampler_mask: 0x8000,
            ..base
        },
        VariantKey {
            depth_fetch_mask: 0x8000,
            ..base
        },
        VariantKey {
            fetch4_mask: 0x8000,
            ..base
        },
        VariantKey {
            fetch4_alpha_mask: 0x8000,
            ..base
        },
        VariantKey {
            raw_depth_red_mask: 0x8000,
            ..base
        },
        VariantKey {
            volume_sampler_mask: 0x8000,
            ..base
        },
        VariantKey {
            cube_sampler_mask: 0x8000,
            ..base
        },
        VariantKey {
            point_filter_mask: 0x8000,
            ..base
        },
        VariantKey {
            tt_projected_mask: 0x80,
            ..base
        },
        VariantKey {
            color_out_mask: 0x80,
            ..base
        },
        VariantKey {
            sample_mask: 0x80,
            ..base
        },
        VariantKey {
            flags: VariantFlags::VERTEX_FOG,
            ..base
        },
        VariantKey {
            flags: VariantFlags::MULTISAMPLED,
            ..base
        },
        VariantKey {
            flags: VariantFlags::all(),
            ..base
        },
    ];
    for (index, left) in changed.iter().enumerate() {
        assert_ne!(
            variant_words(left),
            variant_words(&base),
            "field {index} is compared"
        );
        for right in &changed[index + 1..] {
            assert_ne!(
                variant_words(left),
                variant_words(right),
                "fields do not overlap"
            );
        }
    }
    let memo = LibraryMemo {
        ps_record: 8,
        ps_variant: changed[13],
        ..LibraryMemo::default()
    };
    assert!(memo.holds_ps(8, &changed[13]));
    assert!(!memo.holds_ps(8, &base));
    assert!(!memo.holds_ps(16, &changed[13]));
}

#[test]
fn lod_table_copies_at_one_address_answer_for_their_own_snapshot_records() {
    // A draw keyed for the vertex LOD table passes a copy of its snapshot
    // record that lives in the same local slot for every such draw, so the
    // memo identity must come from the snapshot record, and must tell the
    // record's two keys apart.
    let mut libraries = StageLibraries::default();
    let first = programmable_vs(1);
    let second = programmable_vs(3);
    let ps = programmable_ps(2);
    let ps_view = PsSourceView::Programmable(&ps);
    libraries.record_ps(ps_view, variant(0), Some(handles(20)));
    libraries.record_vs(
        VsSourceView::Programmable(&with_lod_table(&first)),
        Some(handles(10)),
    );
    libraries.record_vs(
        VsSourceView::Programmable(&with_lod_table(&second)),
        Some(handles(30)),
    );
    libraries.record_vs(VsSourceView::Programmable(&first), Some(handles(50)));

    let mut slot = with_lod_table(&first);
    let answer = |libraries: &mut StageLibraries, keyed: &ProgrammableVsSource, record| {
        libraries
            .lookup_views(
                VsSourceView::Programmable(keyed),
                VsSourceView::Programmable(record),
                ps_view,
                variant(0),
            )
            .map(raw_pair)
    };
    assert_eq!(answer(&mut libraries, &slot, &first), Some((10, 20)));
    slot = with_lod_table(&second);
    assert_eq!(
        answer(&mut libraries, &slot, &second),
        Some((30, 20)),
        "the second shader's copy at the first one's address gets its own library"
    );
    assert_eq!(answer(&mut libraries, &first, &first), Some((50, 20)));
    slot = with_lod_table(&first);
    assert_eq!(
        answer(&mut libraries, &slot, &first),
        Some((10, 20)),
        "one record keyed with and without the table is two memo identities"
    );
    let record = VsSourceView::Programmable(&first);
    assert_ne!(
        vs_memo_identity(VsSourceView::Programmable(&slot), record, vs_record(record)),
        vs_memo_identity(record, record, vs_record(record))
    );
}

#[test]
fn a_fixed_function_record_keyed_without_point_scale_is_a_memo_identity_of_its_own() {
    let mut record = fixed_vs(0);
    record.key.flags.insert(FfVsFlags::POINT_SCALE);
    let snapshot = VsSourceView::FixedFunction(&record);
    let ps = fixed_ps(false);
    let mut sources = CanonicalSources::default();
    let draw = sources.resolve(snapshot, PsSourceView::FixedFunction(&ps));
    let VsSourceView::FixedFunction(canonical) = draw.vs else {
        panic!("a fixed-function record resolves to a fixed-function source");
    };
    let keyed = canonical
        .without_point_scale()
        .expect("a scaled key has a copy");
    let identity = |vs| vs_memo_identity(vs, draw.vs, draw.vs_record);
    let own = identity(draw.vs);
    let copy = identity(VsSourceView::FixedFunction(&keyed));
    assert_eq!(
        own,
        vs_record(snapshot),
        "the snapshot record names the source"
    );
    assert_eq!(copy, own | 0b10);
}

/// An unlit fixed-function vertex source, with `D3DRS_COLORVERTEX` as given.
fn unlit_vs(color_vertex: bool) -> FixedVsSource {
    let mut source = fixed_vs(0);
    source.key.flags.set(FfVsFlags::COLOR_VERTEX, color_vertex);
    source
}

#[test]
fn raw_keys_that_differ_in_an_unread_state_share_one_library_and_one_disk_key() {
    // An unlit vertex function reads no material source, so the vertex
    // colour switch is state the API thread sends and the shader never reads.
    let (plain, coloured) = (unlit_vs(false), unlit_vs(true));
    assert_ne!(plain.key, coloured.key, "the raw keys differ");
    let ps = fixed_ps(false);
    let ps_view = PsSourceView::FixedFunction(&ps);
    let mut libraries = StageLibraries::default();
    libraries.record_ff_ps(ps.key.canonical(), variant(0), Some(handles(90)));

    let mut sources = CanonicalSources::default();
    let draw = sources.resolve(VsSourceView::FixedFunction(&plain), ps_view);
    let plain_disk_key = draw.vs.disk_key();
    libraries.record_vs(draw.vs, Some(handles(80)));
    assert_eq!(
        libraries
            .lookup_ready(&draw, draw.vs, variant(0))
            .map(raw_pair),
        Some((80, 90))
    );

    libraries.begin_packet();
    let mut sources = CanonicalSources::default();
    let draw = sources.resolve(VsSourceView::FixedFunction(&coloured), ps_view);
    assert_eq!(draw.vs.disk_key(), plain_disk_key, "one disk record");
    assert_eq!(
        libraries
            .lookup_ready(&draw, draw.vs, variant(0))
            .map(raw_pair),
        Some((80, 90)),
        "the other raw key finds the library the first one built"
    );
}

/// The canonical vertex key the slot holds.
fn held_vs_key(sources: &CanonicalSources) -> &FfVsKey {
    &sources.vs.as_ref().expect("a resolved slot").source.key
}

/// The canonical pixel key the slot holds.
fn held_ps_key(sources: &CanonicalSources) -> &FfPsKey {
    &sources.ps.as_ref().expect("a resolved slot").source.key
}

#[test]
fn a_resolved_record_does_not_run_the_canonical_pass_again() {
    let (vs, ps) = (unlit_vs(true), fixed_ps(false));
    let (vs_view, ps_view) = (
        VsSourceView::FixedFunction(&vs),
        PsSourceView::FixedFunction(&ps),
    );
    let mut sources = CanonicalSources::default();
    let _ = sources.resolve(vs_view, ps_view);
    assert_eq!(*held_vs_key(&sources), vs.key.canonical());
    assert_eq!(*held_ps_key(&sources), ps.key.canonical());
    // A pass that ran again would overwrite these marks with the canonical keys.
    let vs_mark = fixed_vs(5).key;
    let ps_mark = FfPsKey {
        tt_projected_mask: 0x80,
        ..fixed_ps(true).key
    };
    sources.vs.as_mut().expect("a resolved slot").source.key = vs_mark.clone();
    sources.ps.as_mut().expect("a resolved slot").source.key = ps_mark.clone();
    let draw = sources.resolve(vs_view, ps_view);
    assert_eq!(draw.vs_record, vs_record(vs_view));
    assert_eq!(draw.ps_record, ps_record(ps_view));
    assert_eq!(
        *held_vs_key(&sources),
        vs_mark,
        "the same record reads the copy"
    );
    assert_eq!(*held_ps_key(&sources), ps_mark);

    // A snapshot that re-sends unchanged states puts equal keys at new
    // addresses: the copies answer for them without the pass.
    let mut vertex_again = unlit_vs(true);
    vertex_again.max_row_count = vs.max_row_count + 3;
    let mut pixel_again = fixed_ps(false);
    pixel_again.bump_env = true;
    let resent = (
        VsSourceView::FixedFunction(&vertex_again),
        PsSourceView::FixedFunction(&pixel_again),
    );
    let draw = sources.resolve(resent.0, resent.1);
    assert_eq!(draw.vs_record, vs_record(resent.0));
    assert_eq!(draw.ps_record, ps_record(resent.1));
    let VsSourceView::FixedFunction(vertex) = draw.vs else {
        panic!("a fixed-function record resolves to a fixed-function source");
    };
    assert_eq!(
        vertex.max_row_count, vertex_again.max_row_count,
        "the record's own row count reaches the copy"
    );
    let PsSourceView::FixedFunction(source) = draw.ps else {
        panic!("a fixed-function record resolves to a fixed-function source");
    };
    assert!(
        source.bump_env,
        "the record's own bump flag reaches the copy"
    );
    assert_eq!(
        *held_vs_key(&sources),
        vs_mark,
        "an equal raw key reads the copy"
    );
    assert_eq!(*held_ps_key(&sources), ps_mark);
    let _ = sources.resolve(resent.0, resent.1);
    assert_eq!(
        *held_vs_key(&sources),
        vs_mark,
        "the new address is the slot's"
    );

    // A record whose key differs runs the pass.
    let fogged = fixed_vs(3);
    let specular = fixed_ps(true);
    let _ = sources.resolve(
        VsSourceView::FixedFunction(&fogged),
        PsSourceView::FixedFunction(&specular),
    );
    assert_eq!(*held_vs_key(&sources), fogged.key.canonical());
    assert_eq!(*held_ps_key(&sources), specular.key.canonical());
}

#[test]
fn a_programmable_record_is_its_own_source() {
    let (vs, ps) = (programmable_vs(1), programmable_ps(2));
    let (vs_view, ps_view) = (
        VsSourceView::Programmable(&vs),
        PsSourceView::Programmable(&ps),
    );
    let mut sources = CanonicalSources::default();
    let draw = sources.resolve(vs_view, ps_view);
    assert_eq!(vs_record(draw.vs), vs_record(vs_view));
    assert_eq!(ps_record(draw.ps), ps_record(ps_view));
    assert_eq!(
        (draw.vs_record, draw.ps_record),
        (vs_record(vs_view), ps_record(ps_view))
    );
    assert!(sources.vs.is_none() && sources.ps.is_none());
}

#[test]
fn the_canonical_pixel_copy_binds_what_its_cascade_reads() {
    let mut ps = fixed_ps(false);
    ps.sampled_stage_mask = 0xFF;
    ps.constant_rows = 9;
    let canonical = ps.key.canonical();
    let vs = fixed_vs(0);
    let mut sources = CanonicalSources::default();
    let draw = sources.resolve(
        VsSourceView::FixedFunction(&vs),
        PsSourceView::FixedFunction(&ps),
    );
    let PsSourceView::FixedFunction(source) = draw.ps else {
        panic!("a fixed-function record resolves to a fixed-function source");
    };
    assert_eq!(source.sampled_stage_mask, canonical.sampled_stage_mask());
    assert_eq!(source.constant_rows, canonical.constant_rows());
    assert_eq!(source.limits_colors, air::limits_colors(&canonical));
}

/// The encoder finds out itself which cascades depend on the samples of the target.
#[test]
fn the_canonical_pixel_copy_knows_whether_it_limits_the_colours() {
    let vs = fixed_vs(0);
    for (argument, expected) in [(0, true), (3, false)] {
        let mut ps = fixed_ps(false);
        ps.key.stages[0].color_op = 2;
        ps.key.stages[0].color_arg1 = argument;
        ps.key.stages[1].color_op = 1;
        let mut sources = CanonicalSources::default();
        let draw = sources.resolve(
            VsSourceView::FixedFunction(&vs),
            PsSourceView::FixedFunction(&ps),
        );
        let PsSourceView::FixedFunction(source) = draw.ps else {
            panic!("a fixed-function record resolves to a fixed-function source");
        };
        assert_eq!(source.limits_colors, expected, "argument {argument}");
    }
}
