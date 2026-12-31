//! Runs a model that convert.py has written: a list of steps with all sizes and all places in the memory. README.md has an overview.
//!
//! The 8-bit weights stay in the file as they are. All other numbers are in one array: first the constants, and then what the
//! steps compute, in places that convert.py has chosen. A model has its own WebAssembly memory, which engine.js makes. After the
//! file, `open` puts there what `Model` describes.
//!
//! Several threads can work on the same model: all of them go through the whole list. A step has a number of tiles, and a thread
//! takes one tile after the other until none is left. Then it waits until the others have finished theirs, and goes on with the
//! next step. So a thread that comes late finds nothing to do in the steps that are done, and nobody has to wait for it.
#![no_std]
// Several arrays have the same index in the loops
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod math;
mod ops;
mod product;
mod steps;

use core::arch::wasm32;
use core::sync::atomic::{AtomicU32, Ordering::SeqCst};

const MAGIC: u32 = 0x3142_4b42;
/// Each helper has a stack of this size. That of the first thread is set by the linker.
const STACK: usize = 1 << 16;
/// How often a thread looks whether the others are ready before it sleeps
const LOOKS: usize = 4000;

#[link(wasm_import_module = "env")]
extern "C" {
    /// Sleeps until `wake` is called with the same address, unless the number there has changed already. Returns 1 after a second.
    fn sleep(at: *const AtomicU32, value: u32) -> u32;
    fn wake(at: *const AtomicU32);
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    wasm32::unreachable()
}

/// The first words of a file
#[repr(C)]
struct Header {
    magic: u32,
    /// The number of steps, and of words in all steps
    steps: u32,
    words: u32,
    /// Constants with 32 bits, and after them those with 16 bits
    floats: u32,
    halves: u32,
    weights: u32,
    /// The size of the array
    size: u32,
    inputs: u32,
    input_count: u32,
    outputs: u32,
    output_count: u32,
    /// The size of what follows for engine.js. It does not come into this memory
    facts: u32,
}

/// How many tiles of a step have been taken, and how many are done
#[repr(C)]
struct Progress {
    taken: AtomicU32,
    done: AtomicU32,
}

#[repr(C)]
struct Model {
    header: &'static Header,
    steps: *const u32,
    weights: *const i8,
    numbers: *mut f32,
    progress: *const Progress,
    stacks: *mut u8,
    threads: u32,
    has_many_registers: bool,
    /// The threads that work on the present run, and `IS_RUNNING`
    state: AtomicU32,
    sleepers: AtomicU32,
}

const IS_RUNNING: u32 = 1 << 31;

/// Opens the model whose file is at `file`, a multiple of 64. Everything after it is free. Returns null if the file is not right or
/// if the memory is too small.
#[no_mangle]
unsafe extern "C" fn open(file: *const u8, length: usize, threads: u32) -> *mut Model {
    let header = &*(file as *const Header);
    let [steps, words, floats, halves] =
        [header.steps, header.words, header.floats, header.halves].map(|n| n as usize);
    let start = size_of::<Header>() + 4 * (words + floats) + 2 * halves;
    if length < size_of::<Header>()
        || header.magic != MAGIC
        || length != start + header.weights as usize
    {
        return core::ptr::null_mut();
    }
    let round = |at: usize| at.next_multiple_of(64);
    let model = round(file as usize + length);
    let progress = round(model + size_of::<Model>());
    let numbers = round(progress + steps * size_of::<Progress>());
    let stacks = round(numbers + 4 * header.size as usize);
    if stacks + (threads as usize - 1) * STACK > wasm32::memory_size(0) << 16 {
        return core::ptr::null_mut();
    }
    let (numbers, constants) = (
        numbers as *mut f32,
        file.add(size_of::<Header>() + 4 * words),
    );
    core::ptr::copy_nonoverlapping(constants as *const f32, numbers, floats);
    for k in 0..halves {
        *numbers.add(floats + k) = half(*(constants.add(4 * floats + 2 * k) as *const u16));
    }
    let model = model as *mut Model;
    model.write(Model {
        header,
        steps: file.add(size_of::<Header>()) as *const u32,
        weights: file.add(start) as *const i8,
        numbers,
        progress: progress as *const Progress,
        stacks: stacks as *mut u8,
        threads,
        has_many_registers: math::has_many_registers(),
        state: AtomicU32::new(0),
        sleepers: AtomicU32::new(0),
    });
    model
}

/// A 16-bit number
fn half(bits: u16) -> f32 {
    let (sign, rest) = ((bits as u32 & 0x8000) << 16, bits as u32 & 0x7fff);
    let size = if rest >= 0x400 {
        f32::from_bits((rest << 13) + 0x3800_0000)
    } else {
        rest as f32 / 16_777_216.0
    };
    f32::from_bits(size.to_bits() | sign)
}

/// Where the inputs go before each run, one after the other
#[no_mangle]
unsafe extern "C" fn inputs(model: &Model) -> *mut f32 {
    model.numbers.add(model.header.inputs as usize)
}

#[no_mangle]
unsafe extern "C" fn outputs(model: &Model) -> *mut f32 {
    model.numbers.add(model.header.outputs as usize)
}

#[no_mangle]
extern "C" fn output_count(model: &Model) -> u32 {
    model.header.output_count
}

/// The end of the stack of a helper, from 0
#[no_mangle]
unsafe extern "C" fn stack(model: &Model, helper: usize) -> *mut u8 {
    model.stacks.add((helper + 1) * STACK)
}

/// Returns false if a helper has stopped in the middle of it. Then the model cannot be used any more.
#[no_mangle]
unsafe extern "C" fn run(model: &Model) -> bool {
    for k in 0..model.header.steps as usize {
        let progress = &*model.progress.add(k);
        progress.taken.store(0, SeqCst);
        progress.done.store(0, SeqCst);
    }
    model.state.store(IS_RUNNING | 1, SeqCst);
    let is_done = go_through(model);
    // The helpers have nothing left to do, but they still use `progress`
    model.state.fetch_and(!IS_RUNNING, SeqCst);
    model.state.fetch_sub(1, SeqCst);
    is_done && wait_for(model, &model.state, 0)
}

/// Works on the present run, if there is one, with the stack that `stack` returned.
#[no_mangle]
unsafe extern "C" fn help(model: &Model) {
    let join = |state| (state & IS_RUNNING != 0).then_some(state + 1);
    if model.state.try_update(SeqCst, SeqCst, join).is_err() {
        return;
    }
    go_through(model);
    if model.state.fetch_sub(1, SeqCst) == 1 {
        wake(&model.state);
    }
}

/// Waits until the number is `wanted`. Returns false after ten seconds, because then another thread is gone.
unsafe fn wait_for(model: &Model, number: &AtomicU32, wanted: u32) -> bool {
    for _ in 0..LOOKS {
        if number.load(SeqCst) == wanted {
            return true;
        }
        core::hint::spin_loop();
    }
    let mut seconds = 0;
    loop {
        model.sleepers.fetch_add(1, SeqCst);
        let now = number.load(SeqCst);
        if now != wanted {
            seconds += sleep(number, now);
        }
        model.sleepers.fetch_sub(1, SeqCst);
        if number.load(SeqCst) == wanted {
            return true;
        }
        if seconds >= 10 {
            return false;
        }
    }
}

/// Returns false if another thread is gone.
unsafe fn go_through(model: &Model) -> bool {
    let mut words = model.steps;
    for number in 0..model.header.steps as usize {
        // The first word is the kind and the number of words
        let (kind, length) = (*words & 0xff, *words >> 8);
        let mut reader = Reader {
            words: words.add(1),
            model,
        };
        let progress = &*model.progress.add(number);
        if !steps::step(kind, &mut reader, &Tiles { model, progress }) {
            return false;
        }
        words = words.add(length as usize);
    }
    true
}

/// Distributes the tiles of a step.
struct Tiles<'a> {
    pub model: &'a Model,
    progress: &'a Progress,
}

impl Tiles<'_> {
    /// Returns false if this thread should stop.
    #[inline(always)]
    pub unsafe fn run(&self, count: usize, mut tile: impl FnMut(usize)) -> bool {
        if self.model.threads == 1 {
            (0..count).for_each(tile);
            return true;
        }
        let Progress { taken, done } = self.progress;
        let mut finished = 0;
        while taken.load(SeqCst) < count as u32 {
            let next = taken.fetch_add(1, SeqCst) as usize;
            if next >= count {
                break;
            }
            tile(next);
            finished += 1;
        }
        if finished > 0
            && done.fetch_add(finished, SeqCst) + finished == count as u32
            && self.model.sleepers.load(SeqCst) > 0
        {
            wake(done);
        }
        wait_for(self.model, done, count as u32)
    }

    /// Divides `count` things into tiles of at least `least`, and runs `part` with the first and last one of each tile.
    #[inline(always)]
    pub unsafe fn split(
        &self,
        count: usize,
        least: usize,
        mut part: impl FnMut(usize, usize),
    ) -> bool {
        // More tiles than threads, because some threads may be slower
        let size = if self.model.threads == 1 {
            count
        } else {
            count.div_ceil(4 * self.model.threads as usize).max(least)
        };
        self.run(count.div_ceil(size), |tile| {
            part(tile * size, ((tile + 1) * size).min(count))
        })
    }
}

/// Reads the words of a step.
struct Reader<'a> {
    words: *const u32,
    pub model: &'a Model,
}

impl Reader<'_> {
    pub unsafe fn next(&mut self) -> usize {
        let word = *self.words;
        self.words = self.words.add(1);
        word as usize
    }
    pub unsafe fn number(&mut self) -> f32 {
        f32::from_bits(self.next() as u32)
    }
    pub unsafe fn array<const N: usize>(&mut self) -> [usize; N] {
        core::array::from_fn(|_| self.next())
    }
    pub unsafe fn place(&mut self) -> *mut f32 {
        let at = self.next();
        self.model.numbers.add(at)
    }
    pub unsafe fn weights(&mut self) -> Option<*const i8> {
        let at = self.next();
        (at != usize::MAX).then(|| self.model.weights.add(at))
    }
    pub unsafe fn optional(&mut self) -> Option<*const f32> {
        let at = self.next();
        (at != usize::MAX).then(|| self.model.numbers.add(at) as *const f32)
    }
    /// Lists start with their length.
    pub unsafe fn list(&mut self) -> &'static [u32] {
        let count = self.next();
        self.slice(count)
    }
    pub unsafe fn slice(&mut self, count: usize) -> &'static [u32] {
        let list = core::slice::from_raw_parts(self.words, count);
        self.words = self.words.add(count);
        list
    }
}
