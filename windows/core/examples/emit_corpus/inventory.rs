//! The `--inventory` report: how many records of a shader cache hold the same shader body.
//!
//! A body is a record's MSL with its entry-point name taken out
//! ([`msl_body_id`]): the name carries the record's key, and is the only text
//! in which two records of one body differ. Per cache the report gives:
//!
//! - per `CachedKind`, the records, the distinct bodies, the records beyond
//!   the first of each body, and the MSL bytes those extra records hold;
//! - the pipeline recipes, the count left once each recipe names its two
//!   shaders by body instead of by key (recipes that then encode alike count
//!   once), and the count left under each recipe rule applied alone on top
//!   of that;
//! - for each body that two or more programmable records of one DXSO program
//!   share, which specialization inputs differ inside the group, as the
//!   number of such groups each input differs in.
//!
//! The recipe rules: (a) blending on with `ONE`/`ZERO`/`ADD` on the colour and
//! the alpha equation counts as blending off when no colour target of the
//! recipe has a float format; (b) the blend state counts as off when no colour
//! target is written ([`PipelineSnapshot::writes_no_color`]); (c) the vertex
//! attributes compare as a set ordered by attribute index, the last of a
//! repeated index winning; (d) a per-instance stream layout counts as a
//! constant one. Blending off is the form the pipeline key gives it: `ONE`,
//! `ZERO`, `ADD` on both equations with separate alpha clear. A recipe stores
//! the blend states as the draw left them, so a blend-off recipe whose stale
//! states differ from that form stays apart under (a) and (b); the `ref` row
//! counts the recipes left when only those stale states are ignored.
//!
//! A cache whose header this build cannot read gets one line naming the
//! versions found. A directory argument stands for its own
//! `mtld3d_shaders.bin` or, without one, for the `mtld3d_shaders.bin` of each
//! directory directly under it.

use std::{
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use mtld3d_core::{
    ids::ProgramId,
    pipeline_state::{PipelineRsBits, PipelineRsFlags, PipelineSnapshot},
    shader_cache::{
        CacheInventory, InventoryError, PipelineRecipe, ShaderRecordRef, ShaderSource, msl_body_id,
        read_inventory_file,
    },
    shader_key::CachedKind,
};
use mtld3d_shared::{
    MetalHandle, VertexAttrDesc,
    mtl::{PixelFormat, VertexStepFunction},
};
use mtld3d_types::{D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_ADD};
use rustc_hash::{FxHashMap, FxHashSet};

/// The file name a cache has beside the game.
const CACHE_FILE: &str = "mtld3d_shaders.bin";

/// The recipe rules, each applied alone after the shader references are replaced by body ids.
const RULES: [Rule; 5] = [
    Rule {
        name: "(a) ONE/ZERO/ADD blending as off, no float target",
        apply: identity_blend_as_off,
    },
    Rule {
        name: "(b) blend state ignored without a colour write",
        apply: blend_ignored_without_color_write,
    },
    Rule {
        name: "(c) vertex attributes as a set by index",
        apply: attributes_as_set,
    },
    Rule {
        name: "(d) per-instance streams as constant",
        apply: instancing_as_constant,
    },
    Rule {
        name: "ref: stale blend states ignored while blending is off",
        apply: stale_blend_ignored,
    },
];

/// Report every cache that `args` names, and fail when one cannot be read at all.
pub fn run(args: &[PathBuf]) -> ExitCode {
    let mut failed = false;
    for arg in args {
        let caches = match expand(arg) {
            Ok(caches) => caches,
            Err(error) => {
                eprintln!("{}: {error}", arg.display());
                failed = true;
                continue;
            }
        };
        for path in caches {
            match read_inventory_file(&path) {
                Ok(inventory) => report(&path, &inventory),
                Err(InventoryError::Io(error)) => {
                    eprintln!("{}: {error}", path.display());
                    failed = true;
                }
                Err(error) => println!("{}: skipped, {error}", path.display()),
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// The records of one `CachedKind` and how many of them repeat a body.
struct KindRow {
    records: usize,
    bodies: usize,
    extra: usize,
    extra_bytes: usize,
}

/// One recipe rule and the row name the report gives it.
struct Rule {
    name: &'static str,
    apply: fn(&mut RecipeParts),
}

/// A recipe's pipeline state and attribute list, as a rule rewrites them.
struct RecipeParts {
    snapshot: PipelineSnapshot,
    attrs: Vec<VertexAttrDesc>,
}

/// The caches a command-line argument names: a file, or a directory as the module says.
fn expand(arg: &Path) -> Result<Vec<PathBuf>, String> {
    if !arg.is_dir() {
        return Ok(vec![arg.to_owned()]);
    }
    let own = arg.join(CACHE_FILE);
    if own.is_file() {
        return Ok(vec![own]);
    }
    let mut caches: Vec<PathBuf> = fs::read_dir(arg)
        .map_err(|error| error.to_string())?
        .filter_map(|entry| Some(entry.ok()?.path().join(CACHE_FILE)))
        .filter(|path| path.is_file())
        .collect();
    if caches.is_empty() {
        return Err(format!("no {CACHE_FILE} in it or in a directory under it"));
    }
    caches.sort();
    Ok(caches)
}

fn report(path: &Path, inventory: &CacheInventory) {
    let records = &inventory.records;
    println!(
        "== {}: {} shader records, {} pipeline recipes{}",
        path.display(),
        records.shaders.len(),
        records.pipelines.len(),
        if inventory.intact {
            ""
        } else {
            ", damaged (counting the records that parsed)"
        }
    );

    let mut rows: [KindRow; 8] = core::array::from_fn(|_| KindRow {
        records: 0,
        bodies: 0,
        extra: 0,
        extra_bytes: 0,
    });
    let mut body_of: FxHashMap<ShaderRecordRef, u64> = FxHashMap::default();
    let mut seen: FxHashSet<ShaderRecordRef> = FxHashSet::default();
    // Programmable records by (kind, DXSO program, body).
    let mut groups: FxHashMap<(CachedKind, u64, u64), Vec<&ShaderSource>> = FxHashMap::default();
    for entry in &records.shaders {
        let body = msl_body_id(entry.kind, entry.key, &entry.msl);
        body_of.insert(ShaderRecordRef::new(entry.kind, entry.key), body);
        let row = &mut rows[entry.kind as usize];
        row.records += 1;
        if seen.insert(ShaderRecordRef::new(entry.kind, body)) {
            row.bodies += 1;
        } else {
            row.extra += 1;
            row.extra_bytes += entry.msl.len();
        }
        if let Some(source) = entry.source() {
            let program = ProgramId::from_tokens(source.tokens()).raw();
            groups
                .entry((entry.kind, program, body))
                .or_default()
                .push(source);
        }
    }

    println!(
        "  {:<8} {:>8} {:>8} {:>8} {:>12}",
        "kind", "records", "bodies", "extra", "extra bytes"
    );
    let mut total = KindRow {
        records: 0,
        bodies: 0,
        extra: 0,
        extra_bytes: 0,
    };
    for kind in (0..=u8::MAX).map_while(CachedKind::from_byte) {
        let row = &rows[kind as usize];
        if row.records == 0 {
            continue;
        }
        println!(
            "  {:<8} {:>8} {:>8} {:>8} {:>12}",
            format!("{kind:?}"),
            row.records,
            row.bodies,
            row.extra,
            row.extra_bytes
        );
        total.records += row.records;
        total.bodies += row.bodies;
        total.extra += row.extra;
        total.extra_bytes += row.extra_bytes;
    }
    println!(
        "  {:<8} {:>8} {:>8} {:>8} {:>12}",
        "total", total.records, total.bodies, total.extra, total.extra_bytes
    );

    println!(
        "  {:<56} {:>8}",
        "pipeline recipes",
        records.pipelines.len()
    );
    println!(
        "  {:<56} {:>8}",
        "shader references replaced by body ids",
        distinct_recipes(&records.pipelines, &body_of, None)
    );
    for rule in &RULES {
        println!(
            "  {:<56} {:>8}",
            rule.name,
            distinct_recipes(&records.pipelines, &body_of, Some(rule))
        );
    }

    let (shared, tally) = differing_fields(&groups);
    println!(
        "  programmable bodies shared by two or more records of one program: {} groups, {} \
         records",
        shared.0, shared.1
    );
    for (name, count) in tally {
        println!("    {name}: {count}");
    }
}

/// The recipes left once shader references name bodies and `rule`, if any, has run.
fn distinct_recipes(
    recipes: &[PipelineRecipe],
    body_of: &FxHashMap<ShaderRecordRef, u64>,
    rule: Option<&Rule>,
) -> usize {
    let by_body = |reference: ShaderRecordRef| {
        let body = body_of
            .get(&reference)
            .expect("the cache reader drops recipes naming an absent shader record");
        ShaderRecordRef::new(reference.kind(), *body)
    };
    let mut keys = FxHashSet::default();
    for recipe in recipes {
        let mut parts = RecipeParts {
            snapshot: recipe.resolve(MetalHandle::NULL, MetalHandle::NULL),
            attrs: recipe.vertex_attrs().to_vec(),
        };
        if let Some(rule) = rule {
            (rule.apply)(&mut parts);
        }
        let rebuilt = PipelineRecipe::from_snapshot(
            by_body(recipe.vs()),
            by_body(recipe.ps()),
            &parts.snapshot,
            &parts.attrs,
        );
        keys.insert(rebuilt.disk_key());
    }
    keys.len()
}

/// Per specialization input, the shared-body groups it differs in, most first.
///
/// Also returns how many groups hold two or more records, and how many records they hold.
fn differing_fields(
    groups: &FxHashMap<(CachedKind, u64, u64), Vec<&ShaderSource>>,
) -> ((usize, usize), Vec<(&'static str, usize)>) {
    let mut shared = (0, 0);
    let mut tally: FxHashMap<&'static str, usize> = FxHashMap::default();
    for sources in groups.values().filter(|sources| sources.len() > 1) {
        shared.0 += 1;
        shared.1 += sources.len();
        let fields: Vec<Vec<(&'static str, u64)>> = sources
            .iter()
            .map(|source| source.specialization_fields())
            .collect();
        for (index, &(name, value)) in fields[0].iter().enumerate() {
            if fields[1..].iter().any(|other| other[index].1 != value) {
                *tally.entry(name).or_default() += 1;
            }
        }
    }
    let mut tally: Vec<(&'static str, usize)> = tally.into_iter().collect();
    tally.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(right.0)));
    (shared, tally)
}

/// Whether a colour target the recipe declares has a float format.
fn has_float_target(snapshot: &PipelineSnapshot) -> bool {
    let float = |format: PixelFormat| {
        matches!(
            format,
            PixelFormat::R16Float
                | PixelFormat::R32Float
                | PixelFormat::Rg16Float
                | PixelFormat::Rg32Float
                | PixelFormat::Rgba16Float
                | PixelFormat::Rgba32Float
        )
    };
    (snapshot.has_color_output() && float(snapshot.color_format))
        || (0..3)
            .any(|index| snapshot.extra.is_present(index) && float(snapshot.extra.formats[index]))
}

/// Turn blending off in the form the pipeline key gives it.
fn blend_off(rs: &mut PipelineRsBits) {
    let one = u8::try_from(D3DBLEND_ONE).expect("D3DBLEND values fit u8");
    let zero = u8::try_from(D3DBLEND_ZERO).expect("D3DBLEND values fit u8");
    let add = u8::try_from(D3DBLENDOP_ADD).expect("D3DBLENDOP values fit u8");
    rs.flags
        .remove(PipelineRsFlags::BLEND_ENABLE | PipelineRsFlags::SEPARATE_ALPHA_BLEND);
    rs.src_blend = one;
    rs.dst_blend = zero;
    rs.blend_op = add;
    rs.src_blend_alpha = one;
    rs.dst_blend_alpha = zero;
    rs.blend_op_alpha = add;
}

/// Rule (a).
///
/// Without separate alpha the alpha equation is the colour one (D3D9 spec).
/// `BOTH*` source factors and `MIN`/`MAX` never read as `ONE`/`ZERO`/`ADD`.
fn identity_blend_as_off(parts: &mut RecipeParts) {
    let identity = |src: u8, dst: u8, op: u8| {
        u32::from(src) == D3DBLEND_ONE
            && u32::from(dst) == D3DBLEND_ZERO
            && u32::from(op) == D3DBLENDOP_ADD
    };
    let rs = &parts.snapshot.rs;
    let alpha_identity = !rs.separate_alpha_blend_enable()
        || identity(rs.src_blend_alpha, rs.dst_blend_alpha, rs.blend_op_alpha);
    if rs.blend_enable()
        && identity(rs.src_blend, rs.dst_blend, rs.blend_op)
        && alpha_identity
        && !has_float_target(&parts.snapshot)
    {
        blend_off(&mut parts.snapshot.rs);
    }
}

/// Rule (b).
fn blend_ignored_without_color_write(parts: &mut RecipeParts) {
    if parts.snapshot.writes_no_color() {
        blend_off(&mut parts.snapshot.rs);
    }
}

/// Rule (c): a vertex descriptor holds one attribute per index, the last one set.
fn attributes_as_set(parts: &mut RecipeParts) {
    let mut set: Vec<VertexAttrDesc> = Vec::with_capacity(parts.attrs.len());
    for attr in parts.attrs.iter().rev() {
        if !set.iter().any(|kept| kept.attr_index == attr.attr_index) {
            set.push(*attr);
        }
    }
    set.sort_by_key(|attr| attr.attr_index);
    parts.attrs = set;
}

/// Rule (d).
fn instancing_as_constant(parts: &mut RecipeParts) {
    for layout in &mut parts.snapshot.stream_layouts {
        if matches!(layout.step, VertexStepFunction::PerInstance) {
            layout.step = VertexStepFunction::Constant;
            layout.step_rate = 0;
        }
    }
}

/// The reference row: the condition under which the pipeline key reads blending as off.
fn stale_blend_ignored(parts: &mut RecipeParts) {
    if !parts.snapshot.rs.blend_enable() || !parts.snapshot.has_color_output() {
        blend_off(&mut parts.snapshot.rs);
    }
}
