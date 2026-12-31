//! The test textures, and the layout of vertices and pixels, for every device.

/// Bytes from one vertex to the next: sixteen `float4` attributes.
pub const VERTEX_BYTES: usize = 256;

/// The float of a vertex an attribute starts at.
///
/// The first sixteen have rows of their own; the others lie across them.
pub const fn attribute_floats(index: usize) -> usize {
    if index < 16 {
        index * 4
    } else {
        (index - 16) * 4 + 1
    }
}

/// The value every pixel of a target starts with.
pub const CLEAR: f32 = -77.0;

/// Bytes of one pixel of a target.
pub const PIXEL_BYTES: usize = 16;

/// A test texture. All but the last two tell their position by their texels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Image {
    /// `x`, `y`, 7 and the level.
    Flat,
    /// `x`, `y`, the face and the level.
    Cube,
    /// `x`, `y`, `z` and the level.
    Volume,
    /// `(x + 8 * y + 32 * level) / 128`.
    Depth,
    /// A 2D texture with another number from zero to one in every lane.
    Varied,
    /// As [`Self::Varied`], with numbers from minus two to two.
    Signed,
}

/// One level of one slice of a texture.
pub struct Mip {
    pub level: usize,
    pub slice: usize,
    pub size: [usize; 3],
    pub bytes: Vec<u8>,
}

impl Image {
    pub const ALL: [Self; 4] = [Self::Flat, Self::Cube, Self::Volume, Self::Depth];
    pub const LEVELS: usize = 3;

    /// Width, height and depth of the top level.
    pub const fn size(self) -> [usize; 3] {
        match self {
            Self::Flat | Self::Depth | Self::Varied | Self::Signed => [8, 4, 1],
            Self::Cube => [4, 4, 1],
            Self::Volume => [8, 4, 2],
        }
    }

    pub const fn texel_bytes(self) -> usize {
        match self {
            Self::Depth => 4,
            _ => PIXEL_BYTES,
        }
    }

    pub fn mips(self) -> Vec<Mip> {
        let slices = if self == Self::Cube { 6 } else { 1 };
        (0..Self::LEVELS)
            .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
            .map(|(level, slice)| Mip {
                level,
                slice,
                size: self.size().map(|side| (side >> level).max(1)),
                bytes: self.texels(level, slice),
            })
            .collect()
    }

    /// The texel of [`Self::Varied`] at a place of a level.
    pub fn varied_texel([x, y]: [usize; 2], level: usize) -> [f32; 4] {
        let first = 4 * (x + 8 * y + 32 * level) + 1;
        [0, 1, 2, 3].map(|lane| number((first + lane) * 149 % 509) / 509.0)
    }

    /// The texel of [`Self::Signed`] at a place of a level.
    pub fn signed_texel(place: [usize; 2], level: usize) -> [f32; 4] {
        Self::varied_texel(place, level).map(|lane| lane.mul_add(4.0, -2.0))
    }

    fn texels(self, level: usize, slice: usize) -> Vec<u8> {
        let [width, height, depth] = self.size().map(|side| (side >> level).max(1));
        let mut texels = Vec::new();
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let third = match self {
                        Self::Flat => 7,
                        Self::Cube => slice,
                        Self::Volume => z,
                        Self::Depth => {
                            texels.push(number(x + 8 * y + 32 * level) / 128.0);
                            continue;
                        }
                        Self::Varied => {
                            texels.extend(Self::varied_texel([x, y], level));
                            continue;
                        }
                        Self::Signed => {
                            texels.extend(Self::signed_texel([x, y], level));
                            continue;
                        }
                    };
                    texels.extend([x, y, third, level].map(number));
                }
            }
        }
        bytes(&texels)
    }
}

pub fn number(value: usize) -> f32 {
    f32::from(u16::try_from(value).expect("a small number"))
}

/// The bytes of `values`, as a buffer or a texture holds them.
pub fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
