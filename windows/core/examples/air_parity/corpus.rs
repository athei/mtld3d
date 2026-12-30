//! The shaders of a cache file that both emitters translate.

use std::{collections::BTreeMap, fs, path::Path};

use mtld3d_core::{
    dxso::{
        self, DxsoProgram, VariantFlags, VariantKey, VsSamplerKinds,
        air::{AirError, Emitter, Metallib},
    },
    shader_cache::{ShaderSource, read_records},
};

/// What a draw adds to the bytecode of a shader.
pub enum Specialization {
    Vertex {
        provided: u16,
        clip_planes: u8,
        kinds: VsSamplerKinds,
    },
    Pixel(VariantKey),
}

/// One record of a cache.
pub struct Shader {
    /// The key of the record, which names the shader in every listing.
    pub key: u64,
    pub program: DxsoProgram,
    pub specialization: Specialization,
}

impl Shader {
    fn new(source: &ShaderSource) -> Result<Self, String> {
        let fields = source.specialization_fields();
        let program =
            dxso::parse(source.tokens()).map_err(|error| format!("parsing: {error:?}"))?;
        let specialization = if fields
            .iter()
            .any(|(name, _)| *name == "provided_input_mask")
        {
            Specialization::Vertex {
                provided: field(&fields, "provided_input_mask"),
                clip_planes: field(&fields, "clip_plane_count"),
                kinds: VsSamplerKinds {
                    volume_mask: field(&fields, "sampler_kinds.volume_mask"),
                    cube_mask: field(&fields, "sampler_kinds.cube_mask"),
                    lod_table: field::<u8>(&fields, "sampler_kinds.lod_table") != 0,
                },
            }
        } else {
            Specialization::Pixel(variant(&fields))
        };
        let again = match &specialization {
            Specialization::Vertex {
                provided,
                clip_planes,
                kinds,
            } => ShaderSource::vertex(&program, *provided, *clip_planes, *kinds),
            Specialization::Pixel(variant) => ShaderSource::pixel(&program, *variant),
        };
        if again.disk_key() != source.disk_key() {
            return Err("this tool does not read every field of the record".to_owned());
        }
        Ok(Self {
            key: source.disk_key(),
            program,
            specialization,
        })
    }

    pub const fn is_vertex(&self) -> bool {
        matches!(self.specialization, Specialization::Vertex { .. })
    }

    /// `vs` or `ps`.
    pub const fn stage(&self) -> &'static str {
        if self.is_vertex() { "vs" } else { "ps" }
    }

    /// The colour targets of a pipeline the shader draws with.
    pub fn colors(&self) -> usize {
        match &self.specialization {
            Specialization::Vertex { .. } => 1,
            Specialization::Pixel(variant) => {
                let bits = variant.color_out_mask.bit_width().max(1);
                usize::try_from(bits).expect("at most eight")
            }
        }
    }

    pub fn air<'a>(&self, emitter: &'a mut Emitter) -> Result<Metallib<'a>, AirError> {
        match &self.specialization {
            Specialization::Vertex {
                provided,
                clip_planes,
                kinds,
            } => emitter.vertex(&self.program, *provided, *clip_planes, *kinds),
            Specialization::Pixel(variant) => emitter.pixel(&self.program, *variant),
        }
    }

    /// The source the MSL emitter writes for the same draw.
    pub fn msl(&self) -> String {
        match &self.specialization {
            Specialization::Vertex {
                provided,
                clip_planes,
                kinds,
            } => dxso::emit_vs_programmable_with(&self.program, *provided, *clip_planes, *kinds),
            Specialization::Pixel(variant) => dxso::emit_ps_programmable(&self.program, *variant),
        }
        .expect("a shader of a cache has MSL")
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

/// The shaders of one cache, pixel shaders first.
pub struct Corpus {
    /// The directory that holds the cache file.
    pub name: String,
    /// Those with AIR, which are the ones every mode measures.
    pub shaders: Vec<Shader>,
}

impl Corpus {
    /// Read a cache, leave out what the AIR emitter refuses and print the counts.
    pub fn load(path: &Path) -> Result<Self, String> {
        let at = |error: String| format!("{}: {error}", path.display());
        let bytes = fs::read(path).map_err(|error| at(error.to_string()))?;
        let records = read_records(&bytes);
        let mut shaders = Vec::new();
        for source in records.shaders.iter().filter_map(|entry| entry.source()) {
            shaders.push(Shader::new(source).map_err(at)?);
        }
        let name = path
            .parent()
            .and_then(Path::file_name)
            .map_or_else(|| "cache".to_owned(), |name| name.to_string_lossy().into());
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
            "\n== {}: {records} programmable records, {} with AIR ({pixel} ps, {vertex} vs), {} \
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
