//! The `--inventory` report: how many records of a shader cache hold the same shader body.
//!
//! A body is a record's MSL ([`msl_body_id`]), the text the runtime builds
//! one library for. Per cache the report gives:
//!
//! - the distinct emitter fingerprints among the shader records, and the
//!   records whose MSL lacks the entry-point name of their kind;
//! - per `CachedKind`, the records, the distinct bodies, the records beyond
//!   the first of each body, and the MSL bytes those extra records hold;
//! - the pipeline recipes as stored, and the recipes left once each names its
//!   two shaders by body ([`count_recipes_by_body`]);
//! - the pipelines: the distinct pairs of shader records with the pipeline
//!   key the runtime builds from a recipe, then the same with shaders named
//!   by body, which is what pre-warm builds, and that count under each
//!   recipe rule applied alone, with the recipes whose key the rule changed
//!   ([`count_pipeline_keys`]);
//! - for each body that two or more programmable records of one DXSO program
//!   share, which specialization inputs differ inside the group, as the
//!   number of such groups each input differs in.
//!
//! The recipe rules ([`PipelineRule`]): (a) blending on with `ONE`/`ZERO`/
//! `ADD` on the colour and the alpha equation counts as blending off when no
//! colour target of the recipe has a float format; (b) blending counts as off
//! when no colour target is written; (c) the vertex attributes compare as a
//! set ordered by index, the last of a repeated index winning; (d) a
//! per-instance stream layout counts as a constant one. (d) is an upper bound:
//! a recipe does not record whether its draw was instanced, so it also merges
//! the pipelines of draws that were. Each rule rewrites the snapshot or
//! attribute list the pipeline key is built from, and the key reads every
//! blend state as off once blending is, so no rule is undone by the key; a
//! rule whose `rewritten` column reads 0 changed no recipe of that cache.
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
    ids::{BodyId, ProgramId},
    shader_cache::{
        CacheInventory, InventoryError, PipelineRule, ShaderRecordRef, ShaderSource,
        count_pipeline_keys, count_recipes_by_body, msl_body_id, read_inventory_file,
    },
    shader_key::CachedKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// The file name a cache has beside the game.
const CACHE_FILE: &str = "mtld3d_shaders.bin";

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
    let mut bodies: FxHashMap<ShaderRecordRef, BodyId> = FxHashMap::default();
    let mut seen: FxHashSet<(CachedKind, BodyId)> = FxHashSet::default();
    let mut emitters: FxHashSet<u64> = FxHashSet::default();
    let mut unnamed = 0;
    // Programmable records by (kind, DXSO program, body).
    let mut groups: FxHashMap<(CachedKind, ProgramId, BodyId), Vec<&ShaderSource>> =
        FxHashMap::default();
    for entry in &records.shaders {
        let body = msl_body_id(entry.kind, &entry.msl);
        if !body.entry_found {
            unnamed += 1;
        }
        emitters.insert(entry.emitter_version());
        bodies.insert(ShaderRecordRef::new(entry.kind, entry.key), body.id);
        let row = &mut rows[entry.kind as usize];
        row.records += 1;
        if seen.insert((entry.kind, body.id)) {
            row.bodies += 1;
        } else {
            row.extra += 1;
            row.extra_bytes += entry.msl.len();
        }
        if let Some(source) = entry.source() {
            let program = ProgramId::from_tokens(source.tokens());
            groups
                .entry((entry.kind, program, body.id))
                .or_default()
                .push(source);
        }
    }

    println!("  {:<56} {:>8}", "emitter fingerprints", emitters.len());
    if emitters.len() > 1 {
        println!(
            "    records of different emitters share a body only where both wrote the same MSL"
        );
    }
    println!(
        "  {:<56} {:>8}",
        "records without their kind's entry-point name", unnamed
    );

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

    // The cache reader drops recipes naming an absent shader record.
    let body_of = |reference: ShaderRecordRef| bodies[&reference];
    println!("  {:<56} {:>8} {:>9}", "", "count", "rewritten");
    println!(
        "  {:<56} {:>8}",
        "pipeline recipes",
        records.pipelines.len()
    );
    println!(
        "  {:<56} {:>8}",
        "recipes naming shaders by body",
        count_recipes_by_body(&records.pipelines, body_of)
    );
    println!(
        "  {:<56} {:>8}",
        "pipelines by shader record",
        count_pipeline_keys(&records.pipelines, |reference| reference, None).distinct
    );
    println!(
        "  {:<56} {:>8}",
        "pipelines by shader body (what pre-warm builds)",
        count_pipeline_keys(&records.pipelines, body_of, None).distinct
    );
    for rule in &PipelineRule::ALL {
        let count = count_pipeline_keys(&records.pipelines, body_of, Some(rule));
        println!(
            "  {:<56} {:>8} {:>9}",
            rule.label(),
            count.distinct,
            count.rewritten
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

/// Per specialization input, the shared-body groups it differs in, most first.
///
/// Also returns how many groups hold two or more records, and how many records they hold.
fn differing_fields(
    groups: &FxHashMap<(CachedKind, ProgramId, BodyId), Vec<&ShaderSource>>,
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
