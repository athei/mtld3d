//! Spells the records of a module as LLVM's text form does.
//!
//! The record layouts and numbers are those of the LLVM bitcode format, not
//! of the encoder, so a test can compare a module with what Apple's compiler
//! prints. Types are left out where the text form only repeats them, and the
//! blocks of a function keep their numbers.

use std::collections::BTreeMap;

use super::reader::{Record, read};

/// Ids of the blocks a module holds.
const MODULE: u64 = 8;
const ATTRIBUTE_LISTS: u64 = 9;
const ATTRIBUTE_GROUPS: u64 = 10;
const CONSTANTS: u64 = 11;
const FUNCTION: u64 = 12;
const METADATA: u64 = 15;
const TYPES: u64 = 17;

/// The parameter index that stands for the function itself.
const FUNCTION_INDEX: u64 = 0xFFFF_FFFF;

/// An entry of the type table.
struct Type {
    text: String,
    /// The types it is made of; a function's result comes first.
    parts: Vec<usize>,
}

/// A value and its type.
struct Value {
    ty: usize,
    text: String,
}

/// A function record.
pub struct Function {
    pub name: String,
    ty: usize,
    /// Its attribute list, or zero.
    list: usize,
}

/// A module, taken apart.
pub struct Module {
    records: Vec<Record>,
    types: Vec<Type>,
    /// Attributes of a parameter or the function, by group.
    groups: BTreeMap<u64, (u64, Vec<String>)>,
    lists: Vec<Vec<u64>>,
    /// The constants and functions of the module.
    values: Vec<Value>,
    functions: Vec<Function>,
    /// Text and operands of each metadata entry.
    metadata: Vec<(String, Vec<usize>)>,
    named: BTreeMap<String, Vec<usize>>,
}

impl Module {
    pub fn new(metallib: &[u8]) -> Self {
        let mut module = Self {
            records: read(metallib),
            types: Vec::new(),
            groups: BTreeMap::new(),
            lists: Vec::new(),
            values: Vec::new(),
            functions: Vec::new(),
            metadata: Vec::new(),
            named: BTreeMap::new(),
        };
        let records = std::mem::take(&mut module.records);
        let names = &records.last().expect("a string table").blob;
        let mut name = String::new();
        let mut constants = 0;
        let head = records.iter().take_while(|record| record.block != FUNCTION);
        for record in head {
            match (record.block, record.code) {
                (TYPES, 19) | (METADATA, 4) => name = characters(&record.operands),
                (TYPES, 1) | (MODULE, 1..=3) => {}
                (TYPES, _) => module.ty(record, &name),
                (ATTRIBUTE_GROUPS, _) => module.group(record),
                (ATTRIBUTE_LISTS, _) => module.lists.push(record.operands.clone()),
                (CONSTANTS, 1) => constants = index(record.operands[0]),
                (CONSTANTS, _) => {
                    let value = module.constant(record, constants);
                    module.values.push(value);
                }
                (MODULE, 8) => module.function(record, names),
                (METADATA, 10) => {
                    let nodes = record.operands.iter().map(|&id| index(id)).collect();
                    module.named.insert(name.clone(), nodes);
                }
                (METADATA, _) => module.metadata(record),
                _ => {}
            }
        }
        module.records = records;
        module
    }

    /// The nodes of a named list.
    pub fn named(&self, name: &str) -> Vec<&str> {
        let nodes = self.named[name].iter();
        nodes.map(|&node| self.metadata[node].0.as_str()).collect()
    }

    /// The nodes of the outputs, then of the arguments of the entry function.
    pub fn signature(&self, stage: &str) -> Vec<&str> {
        let operands = |node: usize| &self.metadata[node].1;
        let [function, outputs, inputs] = operands(self.named[stage][0])[..] else {
            panic!("an entry node has three operands");
        };
        assert_eq!(
            self.metadata[function].0,
            format!("@{}", self.functions[0].name)
        );
        let nodes = operands(outputs).iter().chain(operands(inputs));
        nodes.map(|&node| self.metadata[node].0.as_str()).collect()
    }

    /// The functions, the entry function first.
    pub fn functions(&self) -> &[Function] {
        &self.functions
    }

    /// The declaration of a function, its parameters with their attributes.
    pub fn declaration(&self, function: &Function) -> String {
        let [result, parameters @ ..] = self.types[function.ty].parts.as_slice() else {
            panic!("a function has a result");
        };
        let parameters: Vec<_> = (1..)
            .zip(parameters)
            .map(|(at, &ty)| {
                let mut words = vec![self.types[ty].text.clone()];
                words.extend(self.attributes(function.list, at));
                words.join(" ")
            })
            .collect();
        let result = &self.types[*result].text;
        format!("{result} @{}({})", function.name, parameters.join(", "))
    }

    /// The attributes of a function itself, in alphabetical order.
    pub fn function_attributes(&self, function: &Function) -> String {
        self.sorted(function.list)
    }

    fn sorted(&self, list: usize) -> String {
        let mut attributes = self.attributes(list, FUNCTION_INDEX);
        attributes.sort_unstable();
        attributes.join(" ")
    }

    /// The attributes a list gives a parameter or the function, in group order.
    fn attributes(&self, list: usize, parameter: u64) -> Vec<String> {
        let Some(list) = list.checked_sub(1) else {
            return Vec::new();
        };
        let groups = self.lists[list].iter().map(|group| &self.groups[group]);
        groups
            .filter(|(of, _)| *of == parameter)
            .flat_map(|(_, attributes)| attributes.clone())
            .collect()
    }

    /// The instructions of the entry function, one per line.
    ///
    /// A call carries the attributes of its list behind a `#`.
    pub fn body(&self) -> Vec<String> {
        let start = self
            .records
            .iter()
            .position(|record| record.block == FUNCTION)
            .expect("a body");
        let mut body = Body {
            module: self,
            locals: Vec::new(),
            constants: self.values.len(),
        };
        let parameters = &self.types[self.functions[0].ty].parts[1..];
        for (at, &ty) in parameters.iter().enumerate() {
            let text = format!("%{at}");
            body.locals.push(Value { ty, text });
        }
        let mut lines = Vec::new();
        let mut constants = 0;
        for record in &self.records[start + 1..] {
            match (record.block, record.code) {
                (CONSTANTS, 1) => constants = index(record.operands[0]),
                (CONSTANTS, _) => {
                    body.locals.push(self.constant(record, constants));
                    body.constants += 1;
                }
                (FUNCTION, _) => lines.push(body.instruction(record)),
                _ => {}
            }
        }
        lines
    }

    fn ty(&mut self, record: &Record, name: &str) {
        let operands = &record.operands;
        let text = |at: u64| self.types[index(at)].text.as_str();
        let list = |types: &[u64]| {
            let texts: Vec<_> = types.iter().map(|&at| text(at)).collect();
            texts.join(", ")
        };
        let (text, parts) = match (record.code, operands.as_slice()) {
            (2, _) => ("void".into(), &[][..]),
            (3, _) => ("float".into(), &[][..]),
            (7, [bits]) => (format!("i{bits}"), &[][..]),
            (6 | 20, _) => (format!("%{name}"), operands.get(1..).unwrap_or(&[])),
            (8, [to, space]) => (
                format!("{} addrspace({space})*", text(*to)).replace(" addrspace(0)", ""),
                &operands[..1],
            ),
            (11, [len, of]) => (format!("[{len} x {}]", text(*of)), &operands[1..]),
            (12, [len, of]) => (format!("<{len} x {}>", text(*of)), &operands[1..]),
            (18, [0, members @ ..]) => (format!("{{ {} }}", list(members)), members),
            (18, [1, members @ ..]) => (format!("<{{ {} }}>", list(members)), members),
            (21, [0, parts @ ..]) => {
                let result = text(parts[0]);
                (format!("{result} ({})", list(&parts[1..])), parts)
            }
            _ => panic!("{record:?} is no known type"),
        };
        let parts = parts.iter().map(|&at| index(at)).collect();
        self.types.push(Type { text, parts });
    }

    fn group(&mut self, record: &Record) {
        let [group, parameter, rest @ ..] = record.operands.as_slice() else {
            panic!("a group has an id and a parameter");
        };
        let mut attributes = Vec::new();
        let mut rest = rest.iter().copied();
        while let Some(form) = rest.next() {
            let mut word = || {
                let bytes: Vec<_> = rest.by_ref().take_while(|&byte| byte != 0).collect();
                characters(&bytes)
            };
            attributes.push(match form {
                3 => format!("\"{}\"", word()),
                4 => format!("\"{}\"=\"{}\"", word(), word()),
                _ => {
                    let kind = rest.next().expect("a kind");
                    let value = (form == 1).then(|| rest.next().expect("a value"));
                    attribute(kind, value)
                }
            });
        }
        self.groups.insert(*group, (*parameter, attributes));
    }

    fn function(&mut self, record: &Record, names: &[u8]) {
        let [start, len, ty, _, _, _, list, ..] = record.operands[..] else {
            panic!("a function record has seven operands");
        };
        let name = &names[index(start)..][..index(len)];
        let name = String::from_utf8(name.to_vec()).expect("a name");
        self.values.push(Value {
            ty: index(ty),
            text: format!("@{name}"),
        });
        self.functions.push(Function {
            name,
            ty: index(ty),
            list: index(list),
        });
    }

    fn constant(&self, record: &Record, ty: usize) -> Value {
        let Type { text: name, parts } = &self.types[ty];
        let scalar = |ty: &str, bits: u64| {
            if ty == "float" {
                let value = f32::from_bits(u32::try_from(bits).expect("32 bits"));
                format!("{value:?}")
            } else {
                bits.to_string()
            }
        };
        let text = match (record.code, record.operands.as_slice()) {
            (2, []) => "zeroinitializer".into(),
            (3, []) => "undef".into(),
            (26, []) => "poison".into(),
            (4, [value]) if name == "i1" => (*value != 0).to_string(),
            (4, [value]) => signed(*value).to_string(),
            (6, [bits]) => scalar(name, *bits),
            (22, values) => {
                let of = &self.types[parts[0]].text;
                let values: Vec<_> = values
                    .iter()
                    .map(|&bits| format!("{of} {}", scalar(of, bits)))
                    .collect();
                let values = values.join(", ");
                if name.starts_with('<') {
                    format!("<{values}>")
                } else {
                    format!("[{values}]")
                }
            }
            _ => panic!("{record:?} is no known constant"),
        };
        Value { ty, text }
    }

    fn metadata(&mut self, record: &Record) {
        let operands = &record.operands;
        match record.code {
            1 => {
                let text = format!("!\"{}\"", characters(operands));
                self.metadata.push((text, Vec::new()));
            }
            2 => {
                let value = &self.values[index(operands[1])];
                let text = if value.text.starts_with('@') {
                    value.text.clone()
                } else {
                    format!("{} {}", self.types[index(operands[0])].text, value.text)
                };
                self.metadata.push((text, Vec::new()));
            }
            3 => {
                let nodes: Vec<_> = operands.iter().map(|&id| index(id) - 1).collect();
                let texts: Vec<_> = nodes
                    .iter()
                    .map(|&node| self.metadata[node].0.as_str())
                    .collect();
                let text = format!("!{{{}}}", texts.join(", "));
                self.metadata.push((text, nodes));
            }
            35 => {
                let (lengths, text) = record.blob.split_at(index(operands[1]));
                let mut at = 0;
                let mut start = 0;
                for _ in 0..operands[0] {
                    let len = length(lengths, &mut at);
                    let string = String::from_utf8(text[start..start + len].to_vec());
                    let text = format!("!\"{}\"", string.expect("a string"));
                    self.metadata.push((text, Vec::new()));
                    start += len;
                }
            }
            _ => panic!("{record:?} is no known metadata"),
        }
    }
}

/// The values of the entry function while its instructions are read.
struct Body<'a> {
    module: &'a Module,
    /// The arguments, the constants and the results so far.
    locals: Vec<Value>,
    /// Module values and constants of the function, which take ids and no number.
    constants: usize,
}

impl Body<'_> {
    /// The id of the next result.
    fn next(&self) -> usize {
        self.module.values.len() + self.locals.len()
    }

    fn value(&self, distance: u64) -> &Value {
        let id = self.next() - index(distance);
        let globals = &self.module.values;
        globals
            .get(id)
            .unwrap_or_else(|| &self.locals[id - globals.len()])
    }

    fn text(&self, distance: u64) -> &str {
        &self.value(distance).text
    }

    /// The text of a phi's source, which can come later.
    fn source(&self, distance: u64) -> String {
        let distance = signed(distance);
        if distance > 0 {
            return self.text(distance.unsigned_abs()).to_owned();
        }
        let id = self.next() + index(distance.unsigned_abs());
        format!("%{}", id - self.constants)
    }

    fn list(&self, distances: &[u64]) -> String {
        let texts: Vec<_> = distances.iter().map(|&at| self.text(at)).collect();
        texts.join(", ")
    }

    fn is_float(&self, distance: u64) -> bool {
        self.type_text(self.value(distance).ty) == "float"
    }

    fn type_text(&self, ty: usize) -> &str {
        &self.module.types[ty].text
    }

    fn find(&self, text: &str) -> usize {
        let types = &self.module.types;
        types.iter().position(|ty| ty.text == text).expect("a type")
    }

    fn instruction(&mut self, record: &Record) -> String {
        let part = |ty: usize| self.module.types[ty].parts[0];
        let (ty, text) = match (record.code, record.operands.as_slice()) {
            (2, [a, b, op, flags @ ..]) => {
                let is_float = self.is_float(*a);
                let name = binary(*op, is_float);
                let flags = if is_float {
                    fast_math(flags.first().copied().unwrap_or(0))
                } else {
                    wrapping(flags.first().copied().unwrap_or(0))
                };
                let text = format!("{name}{flags} {}, {}", self.text(*a), self.text(*b));
                (Some(self.value(*a).ty), text)
            }
            (3, [a, to, cast]) => {
                let name = match cast {
                    0 => "trunc",
                    1 => "zext",
                    2 => "sext",
                    11 => "bitcast",
                    _ => panic!("cast {cast}"),
                };
                let to = index(*to);
                let text = format!("{name} {} to {}", self.text(*a), self.type_text(to));
                (Some(to), text)
            }
            (6, [vector, lane]) => (
                Some(part(self.value(*vector).ty)),
                format!("extractelement {}", self.list(&[*vector, *lane])),
            ),
            (7, [vector, value, lane]) => (
                Some(self.value(*vector).ty),
                format!("insertelement {}", self.list(&[*vector, *value, *lane])),
            ),
            (10, []) => (None, "ret void".into()),
            (10, [value]) => (None, format!("ret {}", self.text(*value))),
            (11, [to]) => (None, format!("br {to}")),
            (11, [then, otherwise, condition]) => (
                None,
                format!("br {}, {then}, {otherwise}", self.text(*condition)),
            ),
            (16, [ty, sources @ ..]) => {
                let sources: Vec<_> = sources
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&[value, block]| format!("[ {}, {block} ]", self.source(value)))
                    .collect();
                let text = format!("phi {} {}", self.type_text(index(*ty)), sources.join(", "));
                (Some(index(*ty)), text)
            }
            (20, [address, ty, align, volatile]) => {
                assert_eq!(*volatile, 0);
                let text = format!(
                    "load {}, {}, align {}",
                    self.type_text(index(*ty)),
                    self.text(*address),
                    1 << (align - 1)
                );
                (Some(index(*ty)), text)
            }
            (26, [whole, member]) => {
                let ty = self.module.types[self.value(*whole).ty].parts[index(*member)];
                let text = format!("extractvalue {}, {member}", self.text(*whole));
                (Some(ty), text)
            }
            (27, [whole, value, member]) => {
                let text = format!("insertvalue {}, {member}", self.list(&[*whole, *value]));
                (Some(self.value(*whole).ty), text)
            }
            (28, [a, b, compare, flags @ ..]) => {
                let flags = fast_math(flags.first().copied().unwrap_or(0));
                let compare = comparison(*compare);
                let text = format!("{}{flags} {}", compare.0, compare.1);
                (
                    Some(self.find("i1")),
                    format!("{text} {}", self.list(&[*a, *b])),
                )
            }
            (29, [a, b, condition, flags @ ..]) => {
                let flags = fast_math(flags.first().copied().unwrap_or(0));
                let text = format!("select{flags} {}", self.list(&[*condition, *a, *b]));
                (Some(self.value(*a).ty), text)
            }
            (34, operands) => self.call(operands),
            (43, [1, of, operands @ ..]) => {
                let of = self.type_text(index(*of));
                let text = format!("getelementptr inbounds {of}, {}", self.list(operands));
                // Only a load uses an address, and it names its own type.
                (Some(self.find("void")), text)
            }
            (56, [a, 0, flags]) => {
                let text = format!("fneg{} {}", fast_math(*flags), self.text(*a));
                (Some(self.value(*a).ty), text)
            }
            _ => panic!("{record:?} is no known instruction"),
        };
        let Some(ty) = ty else {
            return text;
        };
        let number = self.next() - self.constants;
        let result = format!("%{number}");
        let line = format!("{result} = {text}");
        self.locals.push(Value { ty, text: result });
        line
    }

    fn call(&self, operands: &[u64]) -> (Option<usize>, String) {
        let [list, convention, rest @ ..] = operands else {
            panic!("a call has a list and a convention");
        };
        // Tail call, explicit type, and float operation flags.
        assert_eq!(convention & !(1 << 17), 0x8001);
        let (flags, rest) = if convention & 1 << 17 == 0 {
            (String::new(), rest)
        } else {
            (fast_math(rest[0]), &rest[1..])
        };
        let [ty, callee, arguments @ ..] = rest else {
            panic!("a call has a type and a callee");
        };
        let types = &self.module.types;
        assert_eq!(self.value(*callee).ty, index(*ty));
        let [result, parameters @ ..] = types[index(*ty)].parts.as_slice() else {
            panic!("a function has a result");
        };
        let passed: Vec<_> = arguments.iter().map(|&at| self.value(at).ty).collect();
        assert_eq!(passed, parameters);
        let list = index(*list);
        let arguments: Vec<_> = (1..)
            .zip(arguments)
            .map(|(at, &argument)| {
                let mut words = self.module.attributes(list, at);
                words.push(self.text(argument).to_owned());
                words.join(" ")
            })
            .collect();
        let mut text = format!(
            "tail call{flags} {}({})",
            self.text(*callee),
            arguments.join(", ")
        );
        let attributes = self.module.sorted(list);
        if !attributes.is_empty() {
            text = format!("{text} #{attributes}");
        }
        let has_result = types[*result].text != "void";
        (has_result.then_some(*result), text)
    }
}

fn index(value: u64) -> usize {
    usize::try_from(value).expect("an index")
}

fn characters(codes: &[u64]) -> String {
    let bytes = codes
        .iter()
        .map(|&code| u8::try_from(code).expect("a byte"));
    String::from_utf8(bytes.collect()).expect("a name")
}

/// A signed value, whose sign is in the lowest bit.
fn signed(value: u64) -> i64 {
    let magnitude = i64::try_from(value >> 1).expect("a small number");
    if value & 1 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Read a length in six-bit chunks from bit `at`.
fn length(bytes: &[u8], at: &mut usize) -> usize {
    let mut value = 0;
    let mut shift = 0;
    loop {
        let mut chunk = 0;
        for bit in 0..6 {
            chunk |= usize::from(bytes[*at / 8] >> (*at % 8) & 1) << bit;
            *at += 1;
        }
        value |= (chunk & 31) << shift;
        shift += 5;
        if chunk & 32 == 0 {
            return value;
        }
    }
}

fn attribute(kind: u64, value: Option<u64>) -> String {
    let name = match kind {
        1 => return format!("align {}", value.expect("an alignment")),
        41 => return format!("dereferenceable({})", value.expect("a size")),
        11 => "nocapture",
        18 => "nounwind",
        20 => "readnone",
        21 => "readonly",
        43 => "convergent",
        45 => "argmemonly",
        53 => "speculatable",
        61 => "willreturn",
        62 => "nofree",
        63 => "nosync",
        70 => "mustprogress",
        71 => "nocallback",
        _ => panic!("{kind} is no known attribute"),
    };
    name.into()
}

fn flags(bits: u64, names: &[(u64, &str)]) -> String {
    let set = names.iter().filter(|(bit, _)| bits & bit != 0);
    let known: u64 = names.iter().map(|(bit, _)| bit).sum();
    assert_eq!(bits & !known, 0, "unknown flags");
    set.flat_map(|&(_, name)| [" ", name]).collect()
}

fn fast_math(bits: u64) -> String {
    let names = [
        (1, "reassoc-or-fast"),
        (2, "nnan"),
        (4, "ninf"),
        (8, "nsz"),
        (16, "arcp"),
        (32, "contract"),
        (64, "afn"),
        (128, "reassoc"),
    ];
    flags(bits, &names)
}

fn wrapping(bits: u64) -> String {
    flags(bits, &[(1, "nuw"), (2, "nsw")])
}

fn binary(op: u64, is_float: bool) -> &'static str {
    match (op, is_float) {
        (0, true) => "fadd",
        (1, true) => "fsub",
        (2, true) => "fmul",
        (4, true) => "fdiv",
        (0, false) => "add",
        (1, false) => "sub",
        (7, false) => "shl",
        (8, false) => "lshr",
        (9, false) => "ashr",
        (10, false) => "and",
        (11, false) => "or",
        (12, false) => "xor",
        _ => panic!("{op} is no known operation"),
    }
}

fn comparison(number: u64) -> (&'static str, &'static str) {
    let names = [
        "false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "uno", "ueq", "ugt", "uge",
        "ult", "ule", "une", "true",
    ];
    match number {
        0..16 => ("fcmp", names[index(number)]),
        32 => ("icmp", "eq"),
        33 => ("icmp", "ne"),
        36 => ("icmp", "ult"),
        _ => panic!("{number} is no known comparison"),
    }
}
