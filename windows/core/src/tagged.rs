//! Tagged fields, the encoding of every record the shader cache stores.
//!
//! A record is a list of fields, each `tag u8 | len u32 LE | payload`. A field
//! at its default is left out, so a field added later, with a default that
//! means the old behaviour, changes neither the bytes of an old record nor a
//! hash over them.
//!
//! Fields are written and read in ascending tag order. A reader asks for each
//! tag it knows and gets the default when the next field is another one, and
//! [`FieldReader::read_all`] refuses what is left over. That is how an unknown,
//! retired, repeated or misplaced tag refuses the whole record.
//!
//! The rules for a table of tags: a new field takes the next free number, a
//! field whose meaning changes takes a new number and leaves its old one
//! listed as retired, and no number is used twice.

/// Bytes before a field's payload: the tag and the payload's length.
const FIELD_HEADER_LEN: usize = 5;

/// A plain value with a fixed little-endian width.
pub trait Scalar: Copy + PartialEq {
    /// Append the value's bytes.
    fn append(self, out: &mut Vec<u8>);

    /// The value of a payload; `None` for a payload of another width or an invalid value.
    fn parse(payload: &[u8]) -> Option<Self>;
}

macro_rules! integer_scalar {
    ($($ty:ty),+) => {$(
        impl Scalar for $ty {
            fn append(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }

            fn parse(payload: &[u8]) -> Option<Self> {
                Some(Self::from_le_bytes(payload.try_into().ok()?))
            }
        }
    )+};
}

integer_scalar!(u8, u16, u32, u64);

impl Scalar for bool {
    fn append(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }

    fn parse(payload: &[u8]) -> Option<Self> {
        match payload {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        }
    }
}

/// Appends the fields of one record, in ascending tag order.
pub struct FieldWriter<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> FieldWriter<'a> {
    pub const fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    /// Write `value` unless it is `default`.
    pub fn scalar<T: Scalar>(&mut self, tag: u8, value: T, default: T) {
        if value != default {
            self.required(tag, value);
        }
    }

    /// Write `value` whatever it is, for a field without a default.
    pub fn required<T: Scalar>(&mut self, tag: u8, value: T) {
        self.payload(tag, |out| value.append(out));
    }

    /// Write the bytes `append` adds, even when it adds none.
    pub fn payload(&mut self, tag: u8, append: impl FnOnce(&mut Vec<u8>)) {
        let start = self.open(tag);
        append(self.out);
        self.close(start);
    }

    /// Write the fields `write` adds as one field, unless it adds none.
    pub fn nested(&mut self, tag: u8, write: impl FnOnce(&mut FieldWriter<'_>)) {
        let start = self.open(tag);
        write(&mut FieldWriter::new(self.out));
        if self.out.len() == start {
            self.out.truncate(start - FIELD_HEADER_LEN);
        } else {
            self.close(start);
        }
    }

    /// Write `elements` as one field, element `i` by `write` under tag `i`.
    ///
    /// `write` leaves an element at its default out as any field is, so the
    /// array can grow by elements at their default.
    ///
    /// # Panics
    ///
    /// Panics past 256 elements, more than a tag can number.
    pub fn array<T>(
        &mut self,
        tag: u8,
        elements: &[T],
        write: impl Fn(&mut FieldWriter<'_>, u8, &T),
    ) {
        self.nested(tag, |fields| {
            for (index, element) in elements.iter().enumerate() {
                let index = u8::try_from(index).expect("a tagged array has at most 256 elements");
                write(fields, index, element);
            }
        });
    }

    /// Start a field and return where its payload starts.
    fn open(&mut self, tag: u8) -> usize {
        self.out.push(tag);
        self.out.extend_from_slice(&[0; FIELD_HEADER_LEN - 1]);
        self.out.len()
    }

    /// Fill in the length of the field whose payload starts at `start`.
    fn close(&mut self, start: usize) {
        let len = u32::try_from(self.out.len() - start).expect("a tagged field is below 4 GiB");
        self.out[start - 4..start].copy_from_slice(&len.to_le_bytes());
    }
}

/// Takes the fields of one record, in ascending tag order.
///
/// Every method returns `None` for a record that cannot be read.
pub struct FieldReader<'a> {
    bytes: &'a [u8],
}

impl<'a> FieldReader<'a> {
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    /// Read a whole record with `read`; `None` when it leaves a field over.
    pub fn read_all<T>(bytes: &'a [u8], read: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let mut fields = FieldReader::new(bytes);
        let value = read(&mut fields)?;
        fields.finish()?;
        Some(value)
    }

    /// The value of `tag`, or `default` when the field was left out.
    pub fn scalar<T: Scalar>(&mut self, tag: u8, default: T) -> Option<T> {
        if self.is_next(tag) {
            self.required(tag)
        } else {
            Some(default)
        }
    }

    /// The value of a field that is always written.
    pub fn required<T: Scalar>(&mut self, tag: u8) -> Option<T> {
        T::parse(self.payload(tag)?)
    }

    /// The bytes of a field that is always written.
    pub fn payload(&mut self, tag: u8) -> Option<&'a [u8]> {
        let (header, rest) = self.bytes.split_first_chunk::<FIELD_HEADER_LEN>()?;
        let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]);
        let (payload, rest) = rest.split_at_checked(usize::try_from(len).ok()?)?;
        if header[0] != tag {
            return None;
        }
        self.bytes = rest;
        Some(payload)
    }

    /// The inner fields of `tag`, read by `read` from an empty record when they were left out.
    pub fn nested<T>(&mut self, tag: u8, read: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let payload = if self.is_next(tag) {
            self.payload(tag)?
        } else {
            &[]
        };
        Self::read_all(payload, read)
    }

    /// An array of `N` elements, element `i` by `read` under tag `i`.
    ///
    /// `initial` only fills the array until `read` replaces each element.
    ///
    /// # Panics
    ///
    /// Panics for an array longer than a tag can number.
    pub fn array<T: Copy, const N: usize>(
        &mut self,
        tag: u8,
        initial: T,
        read: impl Fn(&mut Self, u8) -> Option<T>,
    ) -> Option<[T; N]> {
        self.nested(tag, |fields| {
            let mut elements = [initial; N];
            for (index, element) in elements.iter_mut().enumerate() {
                let index = u8::try_from(index).expect("a tagged array has at most 256 elements");
                *element = read(fields, index)?;
            }
            Some(elements)
        })
    }

    /// Up to `max` elements none of which is ever left out, element `i` by `read` under tag `i`.
    pub fn list<T>(
        &mut self,
        tag: u8,
        max: u8,
        read: impl Fn(&mut Self, u8) -> Option<T>,
    ) -> Option<Vec<T>> {
        self.nested(tag, |fields| {
            let mut elements = Vec::new();
            for index in 0..max {
                if fields.bytes.is_empty() {
                    break;
                }
                elements.push(read(fields, index)?);
            }
            Some(elements)
        })
    }

    /// Refuse the record when a field is left over.
    const fn finish(self) -> Option<()> {
        if self.bytes.is_empty() {
            Some(())
        } else {
            None
        }
    }

    /// Whether the next field is `tag`; when it is not, `tag` was left out.
    fn is_next(&self, tag: u8) -> bool {
        self.bytes.first() == Some(&tag)
    }
}

#[cfg(test)]
mod tests;
