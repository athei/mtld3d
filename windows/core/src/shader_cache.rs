//! On-disk shader and render-pipeline cache in `mtld3d_shaders.bin`.
//!
//! The file sits next to the host EXE, or in the directory `shaderCache.dir` names.
//!
//! A shader record holds what the shader is emitted from, never emitted
//! code: the DXSO tokens with the inputs of the draw, or the fixed-function
//! key. Each shader key that gets a library, and each render pipeline built,
//! appends one *Single* chunk. The startup prewarm thread emits the shaders,
//! recreates the recorded objects, one library per distinct body, and
//! atomically compacts the file into one *Bundle* chunk when needed.
//!
//! ## File layout ([`CACHE_FORMAT_VERSION`])
//!
//! ```text
//! [file header  12B]  MTLD3DSH | format u32 LE
//! [chunk]*
//! ```
//!
//! Each chunk has a 24-byte plaintext header followed by a zstd frame:
//!
//! ```text
//! [1B kind | 3B _pad | 8B key u64 LE | 4B frame_len u32 LE | 8B xxh3 u64 LE]
//! [frame: frame_len bytes]
//! ```
//!
//! * `kind` ∈ `0..=7` (`CachedKind`) → **Single** chunk. Frame decompresses to
//!   the tagged fields of a [`CacheEntry`]; `key` is its [`CacheEntry::key`].
//! * `kind == RECORD_KIND_PIPELINE` (`0xFE`) → **Single** pipeline recipe, the
//!   tagged fields of a [`PipelineRecipe`]. It names its two shaders by kind
//!   and key and holds no runtime handle.
//! * `kind == RECORD_KIND_BUNDLE` (`0xFF`) → **Bundle** chunk. Frame
//!   decompresses to a concatenation of plain records
//!   (`[1B kind|3B _pad|8B key|4B body_len][body]`, repeated). No inner
//!   checksum: the whole bundle frame is covered by the outer chunk's xxh3.
//! * `xxh3` = `xxh3_64` over `chunk_header[0..16] ++ frame_bytes`. Computed
//!   once at write, verified on read. Mismatch stops parsing because the
//!   length may be corrupt. This mechanism already covers the
//!   frame body, so zstd's own per-frame checksum is left off as redundant.
//!
//! ## What a change to a record costs
//!
//! The fields of a record have permanent tags ([`crate::tagged`]), and one at
//! its default is not stored. A key type that gains a field keeps every
//! record and every key; a record with a tag this build does not know is
//! dropped alone, and with it the recipes that name it. Nothing in the file
//! depends on the emitter, so a change to it needs no edit here. Only a
//! change to the layout above moves [`CACHE_FORMAT_VERSION`], which wipes the
//! file.
//!
//! Robustness comes from the plaintext `frame_len` prefix plus the xxh3:
//! torn writes (frame runs past EOF) ⇒ `break`; xxh3 mismatch ⇒ `break`;
//! decompress failure or an unreadable record ⇒ skip; unknown `kind` ⇒ skip via
//! `frame_len` (forward-compat hook); a file header found where a chunk
//! header belongs ⇒ skip its bytes.
//!
//! This module owns the binary format and the creation of the file that
//! holds it, both pure-Rust and host-testable. It is built only with the
//! `disk-cache` feature: the encoder's write hooks and the pre-warm thread
//! that use it run in `mtld3d-unix`, and the PE DLLs link no zstd. The record
//! kind and the content keys, which the live draw path also needs, live in
//! [`crate::shader_key`].

use std::{
    fmt,
    fs::{self, File, OpenOptions},
    hash::Hasher,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

use rustc_hash::FxHashSet;
use xxhash_rust::xxh3::Xxh3;

use crate::shader_key::CachedKind;

mod entry;
mod inventory;
mod recipe;

/// Version of the chunk layout, not of the records in it.
///
/// A file of another version is wiped. See the module documentation for what
/// does not need a new one.
pub const CACHE_FORMAT_VERSION: u32 = 23;

/// File magic.
///
/// ASCII `MTLD3DSH`. Recognises *our* file vs. unrelated content under
/// the same name.
pub const SHADER_CACHE_MAGIC: [u8; 8] = *b"MTLD3DSH";

/// Bytes of `magic | format version`.
pub const HEADER_LEN: usize = 12;

/// Bytes of `kind | _pad | key | frame_len | xxh3` before the variable zstd frame body.
///
/// The checksum in the last 8 bytes covers the 16 before it and the frame.
pub const CHUNK_HEADER_LEN: usize = 24;

/// Bytes of `kind | _pad | key | body_len` before an inner plain-record body.
///
/// Such records live inside a Bundle chunk's decompressed payload. They have
/// no checksum, since the outer chunk's xxh3 already covers every byte of the
/// bundle.
pub const RECORD_HEADER_LEN: usize = 16;

/// Out-of-band chunk-kind discriminator for a **Bundle** chunk.
///
/// One zstd frame holding many plain records. Outside the `CachedKind`
/// enum range so it round-trips cleanly through `from_byte`.
pub const RECORD_KIND_BUNDLE: u8 = 0xFF;

/// Chunk-kind discriminator for a render-pipeline recipe.
pub const RECORD_KIND_PIPELINE: u8 = 0xFE;

/// zstd level for append records (Single chunks).
///
/// Runs on the encoder thread, which is on the hot path: keep it cheap.
/// The weak per-frame ratio is fine because Single chunks fold into a
/// high-level Bundle on the next launch's compaction.
const ZSTD_APPEND_LEVEL: i32 = 3;

/// zstd level for the startup compaction Bundle.
///
/// Runs once on the pre-warm thread, off any hot path; spend the cycles
/// for a dense long-lived form.
const ZSTD_BUNDLE_LEVEL: i32 = 19;

pub use entry::CacheEntry;
pub use inventory::{KeyCount, PipelineRule, count_pipeline_keys, count_recipes_by_body};
pub use recipe::{PipelineRecipe, ShaderRecordRef};

/// The version a cache header carries.
#[derive(Debug, PartialEq, Eq)]
pub struct CacheHeader {
    pub format_version: u32,
}

impl CacheHeader {
    pub const CURRENT: Self = Self {
        format_version: CACHE_FORMAT_VERSION,
    };
}

/// Parsed and deduplicated cache contents.
pub struct CacheRecords {
    pub shaders: Vec<CacheEntry>,
    pub pipelines: Vec<PipelineRecipe>,
    pub needs_compaction: bool,
    /// End of the last complete, checksum-verified chunk.
    valid_len: usize,
}

impl CacheRecords {
    /// End of the last complete, checksum-verified chunk; short of the file length when torn.
    #[must_use]
    pub const fn valid_len(&self) -> usize {
        self.valid_len
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CacheReadError {
    /// Buffer too short or magic mismatch — almost certainly not our file.
    ///
    /// Caller should leave the file alone.
    WrongMagic,
}

/// Validate the file header and return its version.
///
/// # Errors
///
/// [`CacheReadError::WrongMagic`] if the file is shorter than the header
/// or the leading 8 bytes don't match `SHADER_CACHE_MAGIC`.
///
/// # Panics
///
/// Panics if the slice indexing internally yields an unexpected length —
/// guarded by the header-length check above, so unreachable in practice.
pub fn read_header(bytes: &[u8]) -> Result<CacheHeader, CacheReadError> {
    if bytes.len() < HEADER_LEN || bytes[..8] != SHADER_CACHE_MAGIC {
        return Err(CacheReadError::WrongMagic);
    }
    Ok(CacheHeader {
        format_version: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
    })
}

/// Walk chunks starting after the file header.
///
/// Decompresses each zstd frame and verifies its xxh3.
///
/// Returns deduplicated shader records and pipeline recipes. Recipes whose
/// shader references are absent are discarded.
///
/// `needs_compaction` is `false` only when the file is exactly one
///   well-formed Bundle chunk with no inner duplicates and reached EOF
///   cleanly. `true` whenever anything else was observed: any Single
///   chunks, more than one Bundle, a torn / corrupt / unknown-kind chunk,
///   a stray file header mid-file, trailing partial-header garbage, or
///   duplicate or dangling records. The prewarm thread uses this to decide whether to
///   rewrite the file as a single dense Bundle.
///
/// # Panics
///
/// Panics if the slice indexing internally yields an unexpected length —
/// guarded by the per-chunk-length checks above, so unreachable on a
/// well-formed file.
#[must_use]
pub fn read_records(bytes: &[u8]) -> CacheRecords {
    parse_records(bytes).0
}

/// How many records a cache stores.
pub struct CacheStats {
    pub shaders: usize,
    pub ff_shaders: usize,
    pub pipelines: usize,
    pub needs_compaction: bool,
}

/// Count the records of a cache image without modifying it.
///
/// Uses the runtime parser's checksums, payload validation and deduplication. Unlike
/// runtime recovery, diagnostics reject malformed data rather than report a valid prefix.
///
/// # Errors
///
/// Rejects a wrong header, damaged chunks, malformed records and dangling
/// pipeline references.
pub fn read_stats(bytes: &[u8]) -> Result<CacheStats, &'static str> {
    let header = read_header(bytes).map_err(|_| "not a shader cache")?;
    if header != CacheHeader::CURRENT {
        return Err("incompatible cache format");
    }
    let (records, valid) = parse_records(bytes);
    if !valid {
        return Err("malformed shader cache records");
    }
    Ok(CacheStats {
        shaders: records.shaders.len(),
        ff_shaders: records
            .shaders
            .iter()
            .filter(|entry| !entry.kind().is_programmable())
            .count(),
        pipelines: records.pipelines.len(),
        needs_compaction: records.needs_compaction,
    })
}

/// Every record a cache stores, and whether all of the file was readable.
pub struct CacheInventory {
    /// Shader records and pipeline recipes, deduplicated by identity as the runtime reader does.
    ///
    /// Recipes naming an absent shader record are left out.
    pub records: CacheRecords,
    /// No torn, corrupt or malformed chunk and no recipe naming an absent shader record.
    pub intact: bool,
}

/// Why [`read_inventory`] or [`read_inventory_file`] returned no records.
#[derive(Debug)]
pub enum InventoryError {
    /// The file could not be read.
    Io(std::io::Error),
    /// Shorter than the header, or the magic is not `MTLD3DSH`.
    WrongMagic,
    /// The header names a container format this build does not read.
    Incompatible(CacheHeader),
}

impl fmt::Display for InventoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::WrongMagic => f.write_str("not an mtld3d shader cache (no MTLD3DSH header)"),
            Self::Incompatible(header) => write!(
                f,
                "container format {} (this build reads format {CACHE_FORMAT_VERSION})",
                header.format_version
            ),
        }
    }
}

/// Read every stored record of a cache image, for diagnostics.
///
/// Parses as the runtime does and reports damage through
/// [`CacheInventory::intact`] rather than refusing the records before it.
///
/// # Errors
///
/// [`InventoryError::WrongMagic`] or [`InventoryError::Incompatible`] for a
/// header this build cannot read; the latter carries the version found.
pub fn read_inventory(bytes: &[u8]) -> Result<CacheInventory, InventoryError> {
    let header =
        read_header(bytes).map_err(|CacheReadError::WrongMagic| InventoryError::WrongMagic)?;
    if header != CacheHeader::CURRENT {
        return Err(InventoryError::Incompatible(header));
    }
    let (records, intact) = parse_records(bytes);
    Ok(CacheInventory { records, intact })
}

/// Read every stored record of the cache file at `path`, for diagnostics.
///
/// The file is opened read-only and the sidecar lock is neither created nor
/// taken, so unlike [`load`] this never truncates a torn tail, removes a file
/// of another version or leaves a lock file beside it.
///
/// # Errors
///
/// [`InventoryError::Io`] when the file cannot be read, otherwise as
/// [`read_inventory`].
pub fn read_inventory_file(path: &Path) -> Result<CacheInventory, InventoryError> {
    let bytes = fs::read(path).map_err(InventoryError::Io)?;
    read_inventory(&bytes)
}

/// The records of a cache image, and whether every byte of it was one.
fn parse_records(bytes: &[u8]) -> (CacheRecords, bool) {
    let mut found = FoundRecords::default();
    if bytes.len() < HEADER_LEN {
        return (
            CacheRecords {
                shaders: found.shaders,
                pipelines: found.pipelines,
                needs_compaction: false,
                valid_len: 0,
            },
            false,
        );
    }
    let mut off = HEADER_LEN;
    let mut single_count: usize = 0;
    let mut bundle_count: usize = 0;
    let mut other_chunk = false;

    while off + CHUNK_HEADER_LEN <= bytes.len() {
        if bytes[off..off + 8] == SHADER_CACHE_MAGIC {
            // A file header inside the file is a stray from a duplicate
            // creation: skip its bytes and keep parsing. No chunk header
            // can be mistaken for it, since the magic's leading byte would
            // have to be a `kind` outside `0..=7` and `RECORD_KIND_BUNDLE`.
            other_chunk = true;
            off += HEADER_LEN;
            continue;
        }
        let header_start = off;
        let kind_byte = bytes[off];
        let key = u64::from_le_bytes(bytes[off + 4..off + 12].try_into().unwrap());
        let frame_len = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()) as usize;
        let stored_checksum = u64::from_le_bytes(bytes[off + 16..off + 24].try_into().unwrap());
        let frame_start = off + CHUNK_HEADER_LEN;
        let Some(frame_end) = frame_start.checked_add(frame_len) else {
            // Length overflow ⇒ torn / corrupt. Stop cleanly.
            break;
        };
        if frame_end > bytes.len() {
            // Frame runs past EOF — torn write at the tail. Stop cleanly
            // and leave `off` pointing at the partial chunk so the
            // trailing-bytes check below flags it.
            break;
        }

        let header16: &[u8; 16] = bytes[header_start..header_start + 16].try_into().unwrap();
        let frame = &bytes[frame_start..frame_end];
        if chunk_xxh3(header16, frame) != stored_checksum {
            // Plaintext chunk header or frame body corrupted. We can't
            // trust `frame_len` to skip past this chunk safely (a flipped
            // bit in that field would mis-align every subsequent parse),
            // so stop here. Everything earlier in the file is intact;
            // the compaction rewrite below produces a clean file from
            // it, and any lost trailing chunks recompile next session.
            other_chunk = true;
            break;
        }

        if kind_byte == RECORD_KIND_BUNDLE {
            bundle_count += 1;
            match zstd::decode_all(frame) {
                Ok(plain) => {
                    let parsed = parse_plain_records(&plain);
                    other_chunk |= parsed.malformed;
                    for record in parsed.records {
                        found.push(record);
                    }
                }
                Err(_) => other_chunk = true,
            }
        } else {
            single_count += 1;
            match zstd::decode_all(frame)
                .ok()
                .and_then(|payload| PlainRecord::decode(kind_byte, key, &payload))
            {
                Some(record) => found.push(record),
                None => other_chunk = true,
            }
        }
        off = frame_end;
    }

    // Any bytes between `off` and EOF after the loop are an incomplete
    // chunk header (or the torn-frame `break` above) — treat as garbage
    // that warrants a rewrite.
    let trailing_garbage = off < bytes.len();

    let FoundRecords {
        shaders,
        mut pipelines,
        seen_shaders,
        seen_pipelines: _,
        duplicates,
    } = found;
    let before = pipelines.len();
    pipelines.retain(|recipe| {
        seen_shaders.contains(&recipe.vs()) && seen_shaders.contains(&recipe.ps())
    });
    let dangling = pipelines.len() != before;

    let already_optimal = bundle_count == 1
        && single_count == 0
        && !other_chunk
        && !duplicates
        && !dangling
        && !trailing_garbage;
    (
        CacheRecords {
            shaders,
            pipelines,
            needs_compaction: !already_optimal,
            valid_len: off,
        },
        !other_chunk && !dangling && !trailing_garbage,
    )
}

/// Emit the file header into `buf`.
///
/// Caller writes the buffer to the freshly-created file.
pub fn write_header(buf: &mut Vec<u8>) {
    buf.extend_from_slice(&SHADER_CACHE_MAGIC);
    buf.extend_from_slice(&CACHE_FORMAT_VERSION.to_le_bytes());
}

/// Serialise one Single chunk into `buf`.
///
/// Compresses the record at `ZSTD_APPEND_LEVEL` and stamps the
/// chunk header with an xxh3 over `header_first_16_bytes ++ frame_bytes`.
/// Caller issues a single `write_all` against the open file so the chunk
/// either lands whole or the trailing torn portion gets dropped on next
/// read.
///
/// # Panics
///
/// Panics if the compressed frame exceeds 4 GiB (the wire format encodes
/// `frame_len` as a `u32`), or if zstd's in-memory `encode_all` returns
/// an error (effectively impossible for an `&[u8]` source). Real shader
/// frames are kilobytes, so unreachable in practice.
pub fn write_record(buf: &mut Vec<u8>, entry: &CacheEntry) {
    let mut payload = Vec::new();
    entry.encode(&mut payload);
    let frame = zstd::encode_all(payload.as_slice(), ZSTD_APPEND_LEVEL)
        .expect("zstd encode_all of in-memory shader record");
    push_chunk(buf, entry.kind() as u8, entry.key(), &frame);
}

/// Serialise one pipeline-recipe Single chunk into `buf`.
///
/// # Panics
///
/// Panics if the encoded frame exceeds 4 GiB or if zstd fails to encode
/// the in-memory recipe.
pub fn write_pipeline_record(buf: &mut Vec<u8>, recipe: &PipelineRecipe) {
    let mut payload = Vec::new();
    recipe.encode(&mut payload);
    let frame = zstd::encode_all(payload.as_slice(), ZSTD_APPEND_LEVEL)
        .expect("zstd encode_all of in-memory pipeline recipe");
    push_chunk(buf, RECORD_KIND_PIPELINE, recipe.disk_key(), &frame);
}

/// Serialise one Bundle chunk containing every entry into `buf`.
///
/// The entries are written into a scratch plain-record blob (no
/// per-record checksum — the outer chunk's xxh3 covers everything) then
/// compressed at `ZSTD_BUNDLE_LEVEL`. The pre-warm thread uses this
/// for the one-shot startup rewrite.
///
/// # Panics
///
/// Panics if the compressed frame or any one record exceeds 4 GiB, or if
/// zstd's in-memory `encode_all` returns an error (effectively
/// impossible). Real bundles are hundreds of KB at most.
pub fn write_bundle(buf: &mut Vec<u8>, shaders: &[CacheEntry], pipelines: &[PipelineRecipe]) {
    let mut plain = Vec::new();
    for entry in shaders {
        write_plain_record(&mut plain, entry);
    }
    for recipe in pipelines {
        write_plain_pipeline_record(&mut plain, recipe);
    }
    let frame = zstd::encode_all(plain.as_slice(), ZSTD_BUNDLE_LEVEL)
        .expect("zstd encode_all of in-memory plain-record blob");
    push_chunk(buf, RECORD_KIND_BUNDLE, 0, &frame);
}

/// Result of opening and validating the cache under its sidecar lock.
pub enum CacheLoad {
    Missing,
    Current(CacheRecords),
    InvalidatedVersion(CacheHeader),
    InvalidatedWrongMagic,
}

/// A process-safe append endpoint for shader and pipeline records.
///
/// Each append locks a stable sidecar and reopens the data path. Reopening is
/// required because a concurrent compactor can atomically replace the data
/// file while this value remains alive.
pub struct CacheWriter {
    path: PathBuf,
}

impl CacheWriter {
    /// Open the stable sidecar lock for `path`.
    ///
    /// # Errors
    ///
    /// Any I/O error opening or creating the sidecar.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        drop(open_lock(path)?);
        Ok(Self {
            path: path.to_owned(),
        })
    }

    /// Append one shader record as one locked write.
    ///
    /// # Errors
    ///
    /// Any locking, validation, open, or write error.
    pub fn append_shader(&self, entry: &CacheEntry) -> std::io::Result<()> {
        let mut buf = Vec::new();
        write_record(&mut buf, entry);
        self.append_bytes(&buf)
    }

    /// Append one pipeline recipe as one locked write.
    ///
    /// # Errors
    ///
    /// Any locking, validation, open, or write error.
    pub fn append_pipeline(&self, recipe: &PipelineRecipe) -> std::io::Result<()> {
        let mut buf = Vec::new();
        write_pipeline_record(&mut buf, recipe);
        self.append_bytes(&buf)
    }

    fn append_bytes(&self, bytes: &[u8]) -> std::io::Result<()> {
        let lock = open_lock(&self.path)?;
        lock_exclusive(&lock)?;
        let result = (|| {
            let mut file = open_data_for_append(&self.path)?;
            std::io::Write::write_all(&mut file, bytes)
        })();
        drop(lock);
        result
    }
}

/// Read and validate a cache while excluding appenders and compactors.
///
/// A wrong header is removed and an unreadable tail is truncated before the
/// lock is released. Concurrent writers can then append while this device
/// prewarms without placing records after a tail the parser cannot traverse.
///
/// # Errors
///
/// Any sidecar, lock, read, truncate, or remove error.
pub fn load(path: &Path) -> std::io::Result<CacheLoad> {
    let lock = open_lock(path)?;
    lock_exclusive(&lock)?;
    let result = (|| {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(CacheLoad::Missing);
            }
            Err(error) => return Err(error),
        };
        match read_header(&bytes) {
            Ok(header) if header == CacheHeader::CURRENT => {
                let records = read_records(&bytes);
                if records.valid_len < bytes.len() {
                    let len = u64::try_from(records.valid_len)
                        .map_err(|error| std::io::Error::other(error.to_string()))?;
                    OpenOptions::new().write(true).open(path)?.set_len(len)?;
                    mtld3d_shared::log_once_warn!(
                        target: crate::LOG_TARGET,
                        "shader_cache: discarded unreadable cache tail before reopening for writes"
                    );
                }
                Ok(CacheLoad::Current(records))
            }
            Ok(header) => {
                fs::remove_file(path)?;
                Ok(CacheLoad::InvalidatedVersion(header))
            }
            Err(CacheReadError::WrongMagic) => {
                fs::remove_file(path)?;
                Ok(CacheLoad::InvalidatedWrongMagic)
            }
        }
    })();
    drop(lock);
    result
}

/// Rewrite the latest cache contents into one Bundle while holding the sidecar lock.
///
/// The function rereads after taking the lock, so records appended since a
/// prewarm read are included rather than lost across the atomic rename.
///
/// Returns `(record_count, byte_count)` when a rewrite occurred.
///
/// # Errors
///
/// Any sidecar, lock, read, write, or rename error.
pub fn compact(path: &Path) -> std::io::Result<Option<(usize, usize)>> {
    let lock = open_lock(path)?;
    lock_exclusive(&lock)?;
    let result = (|| {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let header = read_header(&bytes)
            .map_err(|_| std::io::Error::other("cache magic changed before compaction"))?;
        if header != CacheHeader::CURRENT {
            return Err(std::io::Error::other(
                "cache version changed before compaction",
            ));
        }
        let records = read_records(&bytes);
        if !records.needs_compaction {
            return Ok(None);
        }
        let mut buf = Vec::new();
        write_header(&mut buf);
        write_bundle(&mut buf, &records.shaders, &records.pipelines);

        let tmp = temp_sibling(path);
        fs::write(&tmp, &buf)?;
        if let Err(error) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(error);
        }
        Ok(Some((
            records.shaders.len() + records.pipelines.len(),
            buf.len(),
        )))
    })();
    drop(lock);
    result
}

fn open_lock(path: &Path) -> std::io::Result<File> {
    let path = lock_path(path);
    loop {
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
        {
            Ok(lock) => return Ok(lock),
            Err(error) if is_lock_contention(&error) => {
                thread::sleep(Duration::from_micros(200));
            }
            Err(error) => return Err(error),
        }
    }
}

fn lock_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    PathBuf::from(name)
}

fn lock_exclusive(lock: &File) -> std::io::Result<()> {
    loop {
        match lock.lock() {
            Ok(()) => return Ok(()),
            Err(error) if is_lock_contention(&error) => {
                // Wine can return ERROR_LOCK_VIOLATION from a blocking
                // LockFileEx call. Treat it as contention and retry.
                thread::sleep(Duration::from_micros(200));
            }
            Err(error) => return Err(error),
        }
    }
}

fn is_lock_contention(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::WouldBlock
        || (cfg!(windows) && error.raw_os_error() == Some(33))
}

fn open_data_for_append(path: &Path) -> std::io::Result<File> {
    use std::io::{Read as _, Seek as _, Write as _};

    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)?;
    if file.metadata()?.len() == 0 {
        let mut header = Vec::with_capacity(HEADER_LEN);
        write_header(&mut header);
        file.write_all(&header)?;
        return Ok(file);
    }
    file.rewind()?;
    let mut header_bytes = [0u8; HEADER_LEN];
    file.read_exact(&mut header_bytes)?;
    if read_header(&header_bytes).is_ok_and(|header| header == CacheHeader::CURRENT) {
        Ok(file)
    } else {
        Err(std::io::Error::other("cache header changed before append"))
    }
}

// Name a scratch file beside `path`, unique to this process and this call.
fn temp_sibling(path: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}-{seq}.tmp", std::process::id()));
    PathBuf::from(name)
}

// Emit one 24-byte chunk header + zstd frame into `buf`. The checksum is
// computed over the first 16 header bytes (kind/pad/key/frame_len)
// followed by the frame body — the 8-byte checksum field itself is
// excluded.
fn push_chunk(buf: &mut Vec<u8>, kind: u8, key: u64, frame: &[u8]) {
    let frame_len = u32::try_from(frame.len()).expect("compressed frame > 4 GiB");
    let header16 = build_chunk_header16(kind, key, frame_len);
    let checksum = chunk_xxh3(&header16, frame);
    buf.extend_from_slice(&header16);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(frame);
}

// Build the first 16 bytes of a chunk header: kind | _pad | key |
// frame_len. The trailing 8-byte xxh3 lives outside this helper so the
// checksum can be computed over the produced bytes.
const fn build_chunk_header16(kind: u8, key: u64, frame_len: u32) -> [u8; 16] {
    let mut h = [0u8; 16];
    h[0] = kind;
    // h[1..4] = padding (zero).
    let key_bytes = key.to_le_bytes();
    h[4] = key_bytes[0];
    h[5] = key_bytes[1];
    h[6] = key_bytes[2];
    h[7] = key_bytes[3];
    h[8] = key_bytes[4];
    h[9] = key_bytes[5];
    h[10] = key_bytes[6];
    h[11] = key_bytes[7];
    let len_bytes = frame_len.to_le_bytes();
    h[12] = len_bytes[0];
    h[13] = len_bytes[1];
    h[14] = len_bytes[2];
    h[15] = len_bytes[3];
    h
}

// xxh3_64 over `header_first_16_bytes ++ frame_bytes`. The checksum
// field itself is excluded so the value is self-consistent: writer
// computes it before the field exists in the buffer, reader computes it
// from the same span.
fn chunk_xxh3(header16: &[u8; 16], frame: &[u8]) -> u64 {
    let mut h = Xxh3::new();
    h.write(header16);
    h.write(frame);
    h.finish()
}

// Serialise one plain record (16-byte header + encoded shader body)
// into `buf`. Used only as a Bundle chunk's decompressed payload — the
// per-record checksum is intentionally absent there, since the outer
// chunk's xxh3 + the zstd frame integrity already cover every byte.
fn write_plain_record(buf: &mut Vec<u8>, entry: &CacheEntry) {
    let mut body = Vec::new();
    entry.encode(&mut body);
    let body_len = u32::try_from(body.len()).expect("shader record > 4 GiB");
    buf.push(entry.kind() as u8);
    buf.extend_from_slice(&[0u8; 3]);
    buf.extend_from_slice(&entry.key().to_le_bytes());
    buf.extend_from_slice(&body_len.to_le_bytes());
    buf.extend_from_slice(&body);
}

fn write_plain_pipeline_record(buf: &mut Vec<u8>, recipe: &PipelineRecipe) {
    let mut body = Vec::new();
    recipe.encode(&mut body);
    let body_len = u32::try_from(body.len()).expect("pipeline recipe > 4 GiB");
    buf.push(RECORD_KIND_PIPELINE);
    buf.extend_from_slice(&[0u8; 3]);
    buf.extend_from_slice(&recipe.disk_key().to_le_bytes());
    buf.extend_from_slice(&body_len.to_le_bytes());
    buf.extend_from_slice(&body);
}

enum PlainRecord {
    Shader(CacheEntry),
    Pipeline(Box<PipelineRecipe>),
}

impl PlainRecord {
    /// Read the record stored as `kind` under `key`; `None`, logged once, when this build cannot.
    ///
    /// An unknown kind, tag or value refuses the record, and so does a key
    /// other than the one its fields hash to.
    fn decode(kind: u8, key: u64, body: &[u8]) -> Option<Self> {
        let record = if kind == RECORD_KIND_PIPELINE {
            PipelineRecipe::decode(body)
                .filter(|recipe| recipe.disk_key() == key)
                .map(|recipe| Self::Pipeline(Box::new(recipe)))
        } else {
            CachedKind::from_byte(kind)
                .and_then(|kind| CacheEntry::decode(kind, body))
                .filter(|entry| entry.key() == key)
                .map(Self::Shader)
        };
        if record.is_none() {
            mtld3d_shared::log_once_warn!(
                target: crate::LOG_TARGET,
                "shader_cache: dropped a record this build cannot read"
            );
        }
        record
    }
}

struct PlainRecords {
    records: Vec<PlainRecord>,
    malformed: bool,
}

/// The records found so far, one per identity: the first of two equal keys is kept.
#[derive(Default)]
struct FoundRecords {
    shaders: Vec<CacheEntry>,
    pipelines: Vec<PipelineRecipe>,
    seen_shaders: FxHashSet<ShaderRecordRef>,
    seen_pipelines: FxHashSet<u64>,
    /// A record repeated an identity.
    duplicates: bool,
}

impl FoundRecords {
    fn push(&mut self, record: PlainRecord) {
        match record {
            PlainRecord::Shader(entry) => {
                if self.seen_shaders.insert(entry.reference()) {
                    self.shaders.push(entry);
                } else {
                    self.duplicates = true;
                }
            }
            PlainRecord::Pipeline(recipe) => {
                if self.seen_pipelines.insert(recipe.disk_key()) {
                    self.pipelines.push(*recipe);
                } else {
                    self.duplicates = true;
                }
            }
        }
    }
}

// Parse a Bundle chunk's decompressed plain-record payload. Same
// torn-record / unknown-kind / unreadable-record skip discipline as the
// outer chunk parser, applied to the inner layout.
fn parse_plain_records(bytes: &[u8]) -> PlainRecords {
    let mut records = Vec::new();
    let mut off = 0usize;
    let mut malformed = false;
    while off + RECORD_HEADER_LEN <= bytes.len() {
        let kind_byte = bytes[off];
        let key = u64::from_le_bytes(bytes[off + 4..off + 12].try_into().unwrap());
        let body_len = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()) as usize;
        let body_start = off + RECORD_HEADER_LEN;
        let Some(body_end) = body_start.checked_add(body_len) else {
            malformed = true;
            break;
        };
        if body_end > bytes.len() {
            malformed = true;
            break;
        }
        let body = &bytes[body_start..body_end];
        match PlainRecord::decode(kind_byte, key, body) {
            Some(record) => records.push(record),
            None => malformed = true,
        }
        off = body_end;
    }
    malformed |= off != bytes.len();
    PlainRecords { records, malformed }
}

#[cfg(test)]
mod tests;
