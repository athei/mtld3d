//! The shaders of a source that both emitters translate.
//!
//! A cache records the draws. Bytecode has none, so a pixel shader is taken
//! with textures of every type and with projected stages. The keys of the
//! fixed-function pipeline come from [`super::fixed`] and [`super::random`],
//! since a cache keeps no key of it.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    hash::BuildHasher,
    path::{Path, PathBuf},
};

use mtld3d_core::{
    dxso::{
        self, DxsoProgram, FfPsKey, FfVsKey, ShaderType, VariantFlags, VariantKey, VsSamplerKinds,
        air::{AirError, Emitter, Metallib},
    },
    shader_cache::{ShaderSource, read_records},
};
use rustc_hash::FxBuildHasher;

use super::{fixed, random};

/// What both emitters make a shader from.
pub enum Recipe {
    Vertex {
        program: DxsoProgram,
        provided: u16,
        clip_planes: u8,
        kinds: VsSamplerKinds,
    },
    Pixel {
        program: DxsoProgram,
        variant: VariantKey,
    },
    FixedVertex(FfVsKey),
    FixedPixel(FfPsKey, VariantKey),
}

/// One shader of a corpus.
pub struct Shader {
    /// The key of its record, or a hash, which names the shader in every listing.
    pub key: u64,
    pub recipe: Recipe,
}

impl Shader {
    fn new(source: &ShaderSource) -> Result<Self, String> {
        let fields = source.specialization_fields();
        let program =
            dxso::parse(source.tokens()).map_err(|error| format!("parsing: {error:?}"))?;
        let recipe = if fields
            .iter()
            .any(|(name, _)| *name == "provided_input_mask")
        {
            Recipe::Vertex {
                program,
                provided: field(&fields, "provided_input_mask"),
                clip_planes: field(&fields, "clip_plane_count"),
                kinds: VsSamplerKinds {
                    volume_mask: field(&fields, "sampler_kinds.volume_mask"),
                    cube_mask: field(&fields, "sampler_kinds.cube_mask"),
                    lod_table: field::<u8>(&fields, "sampler_kinds.lod_table") != 0,
                },
            }
        } else {
            Recipe::Pixel {
                program,
                variant: variant(&fields),
            }
        };
        let shader = Self::of(recipe);
        if shader.key != source.disk_key() {
            return Err("this tool does not read every field of the record".to_owned());
        }
        Ok(shader)
    }

    /// A shader named by its cache key, or by a hash of its fixed-function key.
    fn of(recipe: Recipe) -> Self {
        let key = match &recipe {
            Recipe::Vertex {
                program,
                provided,
                clip_planes,
                kinds,
            } => ShaderSource::vertex(program, *provided, *clip_planes, *kinds).disk_key(),
            Recipe::Pixel { program, variant } => ShaderSource::pixel(program, *variant).disk_key(),
            Recipe::FixedVertex(key) => FxBuildHasher.hash_one(key),
            Recipe::FixedPixel(key, variant) => FxBuildHasher.hash_one((key, variant)),
        };
        Self { key, recipe }
    }

    /// A shader of bytecode in the draws the module describes.
    fn all_of(tokens: &[u32]) -> Result<Vec<Self>, String> {
        let parse = || dxso::parse(tokens).map_err(|error| format!("parsing: {error:?}"));
        let program = parse()?;
        if program.shader_type == ShaderType::Vertex {
            return Ok(vec![Self::of(Recipe::Vertex {
                program,
                provided: u16::MAX,
                clip_planes: 0,
                kinds: VsSamplerKinds::default(),
            })]);
        }
        let plain = VariantKey::default();
        let variants = [
            plain,
            VariantKey {
                tt_projected_mask: u8::MAX,
                ..plain
            },
            VariantKey {
                cube_sampler_mask: u16::MAX,
                ..plain
            },
            VariantKey {
                volume_sampler_mask: u16::MAX,
                ..plain
            },
        ];
        let shader = |variant| {
            let program = parse()?;
            Ok(Self::of(Recipe::Pixel { program, variant }))
        };
        variants.into_iter().map(shader).collect()
    }

    pub const fn is_vertex(&self) -> bool {
        matches!(self.recipe, Recipe::Vertex { .. } | Recipe::FixedVertex(_))
    }

    /// `vs` or `ps`.
    pub const fn stage(&self) -> &'static str {
        if self.is_vertex() { "vs" } else { "ps" }
    }

    /// The texture types of a vertex shader and the variant of a pixel shader.
    ///
    /// Each has the default in the other stage.
    pub fn draw(&self) -> (VsSamplerKinds, VariantKey) {
        match &self.recipe {
            Recipe::Vertex { kinds, .. } => (*kinds, VariantKey::default()),
            Recipe::FixedVertex(_) => Default::default(),
            Recipe::Pixel { variant, .. } | Recipe::FixedPixel(_, variant) => {
                (VsSamplerKinds::default(), *variant)
            }
        }
    }

    /// The colour targets of a pipeline the shader draws with.
    pub fn colors(&self) -> usize {
        let (_, variant) = self.draw();
        usize::try_from(variant.color_out_mask.bit_width().max(1)).expect("at most eight")
    }

    pub fn air<'a>(&self, emitter: &'a mut Emitter) -> Result<Metallib<'a>, AirError> {
        match &self.recipe {
            Recipe::Vertex {
                program,
                provided,
                clip_planes,
                kinds,
            } => emitter.vertex(program, *provided, *clip_planes, *kinds),
            Recipe::Pixel { program, variant } => emitter.pixel(program, *variant),
            Recipe::FixedVertex(key) => emitter.fixed_vertex(key),
            Recipe::FixedPixel(key, variant) => emitter.fixed_pixel(key, *variant),
        }
    }

    /// The source the MSL emitter writes for the same draw.
    pub fn msl(&self) -> String {
        match &self.recipe {
            Recipe::Vertex {
                program,
                provided,
                clip_planes,
                kinds,
            } => dxso::emit_vs_programmable_with(program, *provided, *clip_planes, *kinds)
                .expect("a shader of a cache has MSL"),
            Recipe::Pixel { program, variant } => {
                dxso::emit_ps_programmable(program, *variant).expect("a shader of a cache has MSL")
            }
            Recipe::FixedVertex(key) => dxso::emit_vs_ff(key),
            Recipe::FixedPixel(key, variant) => dxso::emit_ps_ff(key, *variant),
        }
    }
}

fn field<T: TryFrom<u64>>(fields: &[(&'static str, u64)], name: &str) -> T {
    fields
        .iter()
        .find(|(field, _)| *field == name)
        .and_then(|&(_, value)| T::try_from(value).ok())
        .unwrap_or_else(|| panic!("the record has no {name} of this width"))
}

fn variant(fields: &[(&'static str, u64)]) -> VariantKey {
    let mut flags = VariantFlags::empty();
    for (name, flag) in VariantFlags::all().iter_names() {
        flags.set(flag, field::<u8>(fields, name) != 0);
    }
    VariantKey {
        alpha_func: field(fields, "alpha_func"),
        fog_mode: field(fields, "fog_mode"),
        fog_table_mode: field(fields, "fog_table_mode"),
        linked_input_mask: field(fields, "linked_input_mask"),
        depth_sampler_mask: field(fields, "depth_sampler_mask"),
        depth_fetch_mask: field(fields, "depth_fetch_mask"),
        fetch4_mask: field(fields, "fetch4_mask"),
        fetch4_alpha_mask: field(fields, "fetch4_alpha_mask"),
        raw_depth_red_mask: field(fields, "raw_depth_red_mask"),
        volume_sampler_mask: field(fields, "volume_sampler_mask"),
        cube_sampler_mask: field(fields, "cube_sampler_mask"),
        point_filter_mask: field(fields, "point_filter_mask"),
        tt_projected_mask: field(fields, "tt_projected_mask"),
        color_out_mask: field(fields, "color_out_mask"),
        sample_mask: field(fields, "sample_mask"),
        flags,
    }
}

/// The shaders of every record of a cache.
fn cached(path: &Path) -> Result<Vec<Shader>, String> {
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let records = read_records(&bytes);
    let sources = records.shaders.iter().filter_map(|entry| entry.source());
    sources.map(Shader::new).collect()
}

/// The shaders of a `.dxso` file, whose tokens are little-endian.
fn assembled(path: &Path) -> Result<Vec<Shader>, String> {
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let (tokens, _) = bytes.as_chunks();
    let tokens: Vec<_> = tokens
        .iter()
        .map(|&token| u32::from_le_bytes(token))
        .collect();
    Shader::all_of(&tokens)
}

/// The shaders of the fixed-function keys a name stands for; `None` for any other name.
///
/// `fixed` has the synthetic keys and `random:N` has N random keys of each stage.
fn fixed_function(name: &str) -> Option<Vec<Shader>> {
    let (vertex, pixel) = if name == "fixed" {
        (fixed::vertex_keys(), fixed::pixel_keys())
    } else {
        random::keys(name.strip_prefix("random:")?.parse().ok()?)
    };
    let vertex = vertex.into_iter().map(Recipe::FixedVertex);
    let pixel = pixel.into_iter();
    let recipes = vertex.chain(pixel.map(|(key, variant)| Recipe::FixedPixel(key, variant)));
    Some(recipes.map(Shader::of).collect())
}

/// The `.dxso` files of a directory in the order of their names.
fn bytecode_files(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = fs::read_dir(directory).map_err(|error| error.to_string())?;
    let mut files = Vec::new();
    for entry in entries {
        let path = entry.map_err(|error| error.to_string())?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "dxso")
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// The shaders of one source without repetitions, pixel shaders first.
pub struct Corpus {
    /// The directory of bytecode, the one that holds the cache file, or the name given.
    pub name: String,
    /// Those with AIR, which are the ones every mode measures.
    pub shaders: Vec<Shader>,
}

impl Corpus {
    /// Read shaders, leave out what the AIR emitter refuses and print the counts.
    pub fn load(path: &Path) -> Result<Self, String> {
        let at = |path: &Path, error: String| format!("{}: {error}", path.display());
        let mut shaders = Vec::new();
        let given = path.to_str().and_then(fixed_function);
        let directory = if let Some(given) = given {
            shaders = given;
            Some(path)
        } else if path.is_dir() {
            for file in bytecode_files(path).map_err(|error| at(path, error))? {
                shaders.extend(assembled(&file).map_err(|error| at(&file, error))?);
            }
            Some(path)
        } else {
            shaders.extend(cached(path).map_err(|error| at(path, error))?);
            path.parent()
        };
        let name = directory
            .and_then(Path::file_name)
            .map_or_else(|| "cache".to_owned(), |name| name.to_string_lossy().into());
        let mut keys = BTreeSet::new();
        shaders.retain(|shader: &Shader| keys.insert(shader.key));
        let records = shaders.len();
        let mut emitter = Emitter::new();
        let mut refused = BTreeMap::<_, usize>::new();
        shaders.retain(|shader| match shader.air(&mut emitter) {
            Ok(_) => true,
            Err(error) => {
                let reason = match error {
                    AirError::Unsupported(reason) => reason,
                    AirError::TooLarge => "too large",
                };
                *refused.entry((shader.stage(), reason)).or_default() += 1;
                false
            }
        });
        shaders.sort_by_key(Shader::is_vertex);
        let corpus = Self { name, shaders };
        let [pixel, vertex] = corpus.stages().map(|(_, shaders)| shaders.len());
        println!(
            "\n== {}: {records} shaders, {} with AIR ({pixel} ps, {vertex} vs), {} \
             refused and left out of everything below",
            corpus.name,
            corpus.shaders.len(),
            records - corpus.shaders.len(),
        );
        for ((stage, reason), count) in &refused {
            println!("   refused {count:4} {stage}: {reason}");
        }
        Ok(corpus)
    }

    /// The pixel shaders, then the vertex shaders.
    pub fn stages(&self) -> [(&'static str, &[Shader]); 2] {
        let pixels = self.shaders.partition_point(|shader| !shader.is_vertex());
        let (pixel, vertex) = self.shaders.split_at(pixels);
        [("ps", pixel), ("vs", vertex)]
    }

    /// Keep `limit` shaders spread evenly over the cache, and say so.
    ///
    /// Returns how many there were for each one kept.
    pub fn sample(&mut self, limit: Option<usize>) -> f64 {
        let all = self.shaders.len();
        let kept = limit
            .map_or(all, |limit| limit.clamp(1, all.max(1)))
            .min(all);
        let mut at = 0;
        self.shaders.retain(|_| {
            at += 1;
            at * kept / all != (at - 1) * kept / all
        });
        if kept == all {
            println!("   all {all} shaders measured");
            return 1.0;
        }
        println!("   SAMPLE: {kept} of {all} shaders, evenly spread");
        super::stats::ratio(all, kept)
    }
}
