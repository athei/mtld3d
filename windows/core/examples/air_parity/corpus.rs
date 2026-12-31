//! The shaders of a source that both emitters translate.
//!
//! A cache records the draws. Bytecode has none, so a pixel shader is taken
//! with textures of every type and with projected stages. Keys of the
//! fixed-function pipeline come from [`super::fixed`] and [`super::random`]
//! too, for more of them than a cache has.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use mtld3d_core::{
    dxso::{
        self, Declaration, DxsoProgram, RegKind, ShaderType, VariantKey, VsSamplerKinds,
        air::{AirError, Emitter, Metallib},
    },
    ids::ProgramId,
    shader_cache::{CacheEntry, read_records},
    shader_emit::ShaderProgram,
    shader_key::input::ShaderInput,
};

use super::{differences, fixed, random};

/// What both emitters make a shader from.
pub type Recipe = ShaderInput<ShaderProgram>;

/// One shader of a corpus.
pub struct Shader {
    /// The key of its record, which names the shader in every listing.
    pub key: u64,
    pub recipe: Recipe,
}

impl Shader {
    fn of(recipe: Recipe) -> Self {
        let key = recipe.with_program(|program| program.id).disk_key();
        Self { key, recipe }
    }

    /// A shader of bytecode in the draws the module describes.
    fn all_of(tokens: &[u32]) -> Result<Vec<Self>, String> {
        let program = dxso::parse(tokens).map_err(|error| format!("parsing: {error:?}"))?;
        let parsed = Arc::new(program);
        let program = || ShaderProgram {
            id: ProgramId::from_tokens(tokens),
            parsed: Arc::clone(&parsed),
        };
        if parsed.shader_type == ShaderType::Vertex {
            return Ok(vec![Self::of(Recipe::Vertex {
                program: program(),
                provided_input_mask: declared_inputs(&parsed),
                clip_plane_count: 0,
                sampler_kinds: VsSamplerKinds::default(),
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
            Self::of(Recipe::Pixel {
                program: program(),
                variant,
            })
        };
        Ok(variants.map(shader).into())
    }

    pub const fn is_vertex(&self) -> bool {
        self.recipe.is_vertex()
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
            Recipe::Vertex { sampler_kinds, .. } => (*sampler_kinds, VariantKey::default()),
            Recipe::FixedVertex(_) => Default::default(),
            Recipe::Pixel { variant, .. } | Recipe::FixedPixel { variant, .. } => {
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
        self.recipe.emit_air(emitter)
    }

    /// The source the MSL emitter writes for the same draw.
    pub fn msl(&self) -> String {
        self.recipe
            .emit_msl()
            .expect("a shader of a corpus has MSL")
    }

    /// As [`Self::msl`], with what only AIR does.
    pub fn twin(&self) -> String {
        let source = self.msl();
        match &self.recipe {
            Recipe::Pixel { program, .. } if program.parsed.major < 2 => {
                differences::limit_last_color(&source)
            }
            Recipe::Vertex { program, .. } if program.parsed.major < 2 => {
                let opcodes = program.parsed.instructions.iter().map(|inst| inst.opcode);
                differences::change_vertices_of_model_one(&source, opcodes)
            }
            Recipe::FixedVertex(key) => differences::change_vertices(&source, key.far_reflection()),
            Recipe::FixedPixel { .. } => differences::change_stages(&source),
            _ => source,
        }
    }
}

/// The attributes of a draw that provides everything a vertex shader declares.
fn declared_inputs(program: &DxsoProgram) -> u16 {
    let bit = |declaration: &Declaration| match declaration {
        Declaration::Semantic { reg, .. } if reg.kind == RegKind::Input => {
            1_u16.checked_shl(reg.index.into())
        }
        _ => None,
    };
    program
        .declarations
        .iter()
        .filter_map(bit)
        .fold(0, |mask, bit| mask | bit)
}

/// The shaders of every record of a cache.
fn cached(path: &Path) -> Result<Vec<Shader>, String> {
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let records = read_records(&bytes);
    let inputs = records.shaders.iter().map(CacheEntry::input);
    inputs
        .map(|input| ShaderInput::parse(input).map(Shader::of))
        .collect()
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
    let recipes = vertex.chain(pixel.map(|(key, variant)| Recipe::FixedPixel { key, variant }));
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
