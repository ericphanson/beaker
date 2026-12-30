//! Runs a model that convert.py has written: a list of steps with all sizes and all places in the memory.
//!
//! The 8-bit weights stay in the file as they are. All other numbers are in one array, `memory`: first the constants, and then
//! what the steps compute, in places that convert.py has chosen.

mod math;
mod ops;
mod product;

use ops::Four;
use product::{After, Product, Right, Workspace};

pub struct Engine {
    file: Vec<u8>,
    steps: Vec<u32>,
    weights: usize,
    memory: Vec<f32>,
    inputs: usize,
    input_count: usize,
    outputs: usize,
    output_count: usize,
    workspace: Box<Workspace>,
    has_many_registers: bool,
}

const NOTHING: u32 = u32::MAX;

/// Reads the numbers of a step.
struct Reader<'a> {
    words: &'a [u32],
    memory: *mut f32,
    weights: *const i8,
}

impl Reader<'_> {
    fn next(&mut self) -> usize {
        let word = self.words[0];
        self.words = &self.words[1..];
        word as usize
    }
    fn number(&mut self) -> f32 {
        f32::from_bits(self.next() as u32)
    }
    fn array<const N: usize>(&mut self) -> [usize; N] {
        core::array::from_fn(|_| self.next())
    }
    fn place(&mut self) -> *mut f32 {
        let at = self.next();
        unsafe { self.memory.add(at) }
    }
    fn weights(&mut self) -> *const i8 {
        let at = self.next();
        unsafe { self.weights.add(at) }
    }
    fn optional(&mut self) -> Option<*const f32> {
        let at = self.next();
        (at != NOTHING as usize).then(|| unsafe { self.memory.add(at) as *const f32 })
    }
    fn after(&mut self) -> After {
        let (kind, low, high) = (self.next(), self.number(), self.number());
        match kind {
            0 => After::Nothing,
            1 => After::Limits(low, high),
            2 => After::Sigmoid,
            3 => After::Silu,
            _ => After::Gelu,
        }
    }
}

/// Memory for at least this many numbers, at an address that is a multiple of 16
fn zeros(count: usize) -> Vec<f32> {
    // The allocator returns multiples of 8. One vector is enough for the rest, see Engine::memory.
    vec![0.0; count + 4]
}

impl Engine {
    pub fn open(file: Vec<u8>) -> Engine {
        let word = |at: usize| u32::from_le_bytes(file[4 * at..4 * at + 4].try_into().unwrap()) as usize;
        let [steps, halves, floats, weights, size, inputs, input_count, outputs, output_count] = core::array::from_fn(|k| word(k + 1));
        assert!(word(0) == 0x3142_4b42, "not a model for this engine");
        let mut memory = zeros(size);
        let skip = Self::skip(&memory);
        let mut at = 10;
        let steps = (0..steps).map(|k| word(at + k) as u32).collect::<Vec<_>>();
        at = 4 * (at + steps.len());
        for (k, bytes) in file[at..at + 4 * floats].chunks_exact(4).enumerate() {
            memory[skip + k] = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        at += 4 * floats;
        for (k, bytes) in file[at..at + 2 * halves].chunks_exact(2).enumerate() {
            memory[skip + floats + k] = half(u16::from_le_bytes(bytes.try_into().unwrap()));
        }
        at += 2 * halves;
        assert!(file.len() == at + weights);
        Engine {
            file,
            steps,
            weights: at,
            memory,
            inputs,
            input_count,
            outputs,
            output_count,
            workspace: Workspace::new(),
            has_many_registers: product::has_many_registers(),
        }
    }

    fn skip(memory: &[f32]) -> usize {
        memory.as_ptr().align_offset(16)
    }

    /// The inputs of the model one after the other, and the same for the outputs
    pub fn run(&mut self, inputs: &[f32]) -> &[f32] {
        assert!(inputs.len() >= self.input_count);
        let skip = Self::skip(&self.memory);
        self.memory[skip + self.inputs..][..self.input_count].copy_from_slice(&inputs[..self.input_count]);
        let mut reader = Reader {
            words: &self.steps,
            memory: unsafe { self.memory.as_mut_ptr().add(skip) },
            weights: unsafe { self.file.as_ptr().add(self.weights).cast() },
        };
        while !reader.words.is_empty() {
            unsafe { step(&mut reader, &mut self.workspace, self.has_many_registers) };
        }
        &self.memory[skip + self.outputs..][..self.output_count]
    }
}

/// A 16-bit number
fn half(bits: u16) -> f32 {
    let (sign, rest) = ((bits as u32 & 0x8000) << 16, bits as u32 & 0x7fff);
    let size = if rest >= 0x400 { f32::from_bits((rest << 13) + 0x3800_0000) } else { rest as f32 / 16_777_216.0 };
    f32::from_bits(size.to_bits() | sign)
}

unsafe fn step(reader: &mut Reader, workspace: &mut Workspace, has_many_registers: bool) {
    match reader.next() {
        0 => {
            let [batch, height, columns, width] = reader.array();
            let (left, left_batch, left_steps) = (reader.place(), reader.next(), reader.array());
            let (output, output_batch, output_steps) = (reader.place(), reader.next(), reader.array());
            let bias = reader.optional();
            let after = reader.after();
            let count = reader.next();
            let parts: Vec<(usize, usize)> = (0..count).map(|_| (reader.next(), reader.next())).collect();
            let is_weights = reader.next() == 0;
            let (mut weights, mut numbers) = (None, None);
            if is_weights {
                weights = Some((reader.weights(), reader.place() as *const f32, reader.optional()));
            } else {
                numbers = Some((reader.place() as *const f32, reader.next(), reader.next(), reader.next(), reader.number()));
            }
            for k in 0..batch {
                let right = match (weights, numbers) {
                    (Some((values, columns, rows)), _) => Right::Weights { values, columns, rows },
                    (_, Some((values, batch, next_row, next_column, factor))) => {
                        Right::Numbers { values: values.add(k * batch), next_row, next_column, factor }
                    }
                    _ => unreachable!(),
                };
                let product = Product {
                    left: left.add(k * left_batch),
                    right,
                    output: output.add(k * output_batch),
                    size: [height, columns],
                    left_steps,
                    output_steps,
                    width,
                    parts: &parts,
                    bias,
                    after,
                };
                product.run(0, height * columns, workspace, has_many_registers);
            }
        }
        1 => {
            let size: Four = reader.array();
            let (from, to) = (reader.place(), reader.place());
            ops::copy(from, to, size, [reader.array(), reader.array()]);
        }
        2 => {
            let (kind, size) = (reader.next() as u32, reader.array());
            let (a, b, to) = (reader.place(), reader.place(), reader.place());
            ops::combine(kind, a, b, to, size, [reader.array(), reader.array(), reader.array()]);
        }
        3 => {
            let (kind, size) = (reader.next() as u32, reader.array());
            let (from, to) = (reader.place(), reader.place());
            ops::slow_map(kind, from, to, size, [reader.array(), reader.array()]);
        }
        4 => {
            let after = reader.after();
            let (count, from, to) = (reader.next(), reader.place(), reader.place());
            after.apply(from, to, count);
        }
        5 => {
            let (lines, count, at) = (reader.next(), reader.next(), reader.place());
            for line in 0..lines {
                ops::softmax(at.add(line * count), count);
            }
        }
        6 => {
            let (lines, count, from, to) = (reader.next(), reader.next(), reader.place(), reader.place());
            let (scale, bias, epsilon) = (reader.place(), reader.place(), reader.number());
            for line in 0..lines {
                ops::normalize(from.add(line * count), to.add(line * count), count, scale, bias, epsilon);
            }
        }
        7 => {
            let (from, to) = (reader.weights(), reader.place());
            ops::unpack(from, to, reader.array(), reader.place(), reader.array());
        }
        other => panic!("no step {other}"),
    }
}

/// The functions for compare.mjs
mod exports {
    use super::Engine;

    static mut ENGINE: Option<Engine> = None;
    static mut OUTPUT: *const f32 = core::ptr::null();

    #[link(wasm_import_module = "env")]
    extern "C" {
        fn say(text: *const u8, size: usize);
    }

    #[no_mangle]
    extern "C" fn alloc(size: usize) -> *mut u8 {
        Vec::leak(vec![0; size]).as_mut_ptr()
    }

    #[no_mangle]
    unsafe extern "C" fn open(file: *mut u8, size: usize) -> usize {
        std::panic::set_hook(Box::new(|info| {
            let text = info.to_string();
            say(text.as_ptr(), text.len());
        }));
        ENGINE = Some(Engine::open(Vec::from_raw_parts(file, size, size)));
        0
    }

    #[no_mangle]
    #[allow(static_mut_refs)]
    unsafe extern "C" fn run(inputs: *const f32) -> usize {
        let engine = ENGINE.as_mut().unwrap();
        let outputs = engine.run(core::slice::from_raw_parts(inputs, engine.input_count));
        OUTPUT = outputs.as_ptr();
        outputs.len()
    }

    #[no_mangle]
    unsafe extern "C" fn output() -> *const f32 {
        OUTPUT
    }
}
