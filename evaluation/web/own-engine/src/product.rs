//! Matrix products, which take most of the time. Convolutions are products, too: each pixel of the output is a row.

use crate::math::*;

/// Strips of the second matrix have this many columns, and blocks of it this many rows. A strip of a block fits into the first
/// cache of all processors, and stays there while it is multiplied with `ROWS` rows.
pub const COLUMNS: usize = 16;
const DEPTH: usize = 256;
const ROWS: usize = 192;

/// The second matrix, of which one strip after the other is unpacked.
pub enum Right {
    /// 8-bit weights in strips, with a factor for each column, and another for each row
    Weights { values: *const i8, columns: *const f32, rows: Option<*const f32> },
    /// Numbers that the model has computed, and one factor for all
    Numbers { values: *const f32, next_row: usize, next_column: usize, factor: f32 },
}

impl Right {
    /// Writes `depth` rows of a strip, from row `first`.
    #[inline(never)]
    unsafe fn unpack(&self, strip: usize, first: usize, depth: usize, all_rows: usize, width: usize, to: *mut f32) {
        match *self {
            Right::Weights { values, columns, rows } => {
                let columns = columns.add(strip * COLUMNS);
                let columns: [v128; 4] = core::array::from_fn(|j| v128_load(columns.add(4 * j).cast()));
                let values = values.add((strip * all_rows + first) * COLUMNS);
                for row in 0..depth {
                    let bytes = v128_load(values.add(row * COLUMNS).cast());
                    let (low, high) = (i16x8_extend_low_i8x16(bytes), i16x8_extend_high_i8x16(bytes));
                    let four = [
                        i32x4_extend_low_i16x8(low),
                        i32x4_extend_high_i16x8(low),
                        i32x4_extend_low_i16x8(high),
                        i32x4_extend_high_i16x8(high),
                    ];
                    let factor = rows.map(|rows| v128_load32_splat(rows.add(first + row).cast()));
                    for j in 0..4 {
                        let mut value = f32x4_mul(f32x4_convert_i32x4(four[j]), columns[j]);
                        if let Some(factor) = factor {
                            value = f32x4_mul(value, factor);
                        }
                        v128_store(to.add(row * COLUMNS + 4 * j).cast(), value);
                    }
                }
            }
            Right::Numbers { values, next_row, next_column, factor } => {
                let values = values.add(first * next_row + strip * COLUMNS * next_column);
                for column in 0..width {
                    let (mut from, mut to) = (values.add(column * next_column), to.add(column));
                    for _ in 0..depth {
                        *to = *from * factor;
                        (from, to) = (from.add(next_row), to.add(COLUMNS));
                    }
                }
            }
        }
    }
}

/// What the sums start with.
#[derive(Clone, Copy)]
enum Start {
    Zero,
    Bias(*const f32),
    Output,
}

/// Adds the products of R rows and a strip of V * 4 columns. `parts` are the places of the numbers of a row: offsets and lengths.
#[inline(never)]
unsafe fn multiply<const R: usize, const V: usize>(
    rows: *const *const f32,
    parts: &[(usize, usize)],
    mut strip: *const f32,
    outputs: *const *mut f32,
    start: Start,
    limits: Option<(f32, f32)>,
    width: usize,
) {
    let mut sums = [[f32x4_splat(0.0); V]; R];
    let is_whole = width >= 4 * V;
    let mut rest = [[0f32; COLUMNS]; R];
    let output: [*mut f32; R] = core::array::from_fn(|r| if is_whole { *outputs.add(r) } else { rest[r].as_mut_ptr() });
    match start {
        Start::Zero => {}
        Start::Bias(bias) => {
            for r in 0..R {
                for j in 0..V {
                    sums[r][j] = v128_load(bias.add(4 * j).cast());
                }
            }
        }
        Start::Output => {
            for r in 0..R {
                if !is_whole {
                    core::ptr::copy_nonoverlapping(*outputs.add(r), output[r], width);
                }
                for j in 0..V {
                    sums[r][j] = v128_load(output[r].add(4 * j).cast());
                }
            }
        }
    }
    for &(offset, length) in parts {
        let mut row: [*const f32; R] = core::array::from_fn(|r| (*rows.add(r)).add(offset));
        for _ in 0..length {
            let values: [v128; V] = core::array::from_fn(|j| v128_load(strip.add(4 * j).cast()));
            for r in 0..R {
                let factor = v128_load32_splat(row[r].cast());
                for j in 0..V {
                    sums[r][j] = madd(values[j], factor, sums[r][j]);
                }
                row[r] = row[r].add(1);
            }
            strip = strip.add(COLUMNS);
        }
    }
    if let Some((low, high)) = limits {
        let (low, high) = (f32x4_splat(low), f32x4_splat(high));
        for r in 0..R {
            for j in 0..V {
                sums[r][j] = f32x4_pmin(high, f32x4_pmax(low, sums[r][j]));
            }
        }
    }
    for r in 0..R {
        for j in 0..V {
            v128_store(output[r].add(4 * j).cast(), sums[r][j]);
        }
        if !is_whole {
            core::ptr::copy_nonoverlapping(output[r], *outputs.add(r), width);
        }
    }
}

type Multiply = unsafe fn(*const *const f32, &[(usize, usize)], *const f32, *const *mut f32, Start, Option<(f32, f32)>, usize);

/// x86 processors have 16 registers for vectors, and ARM processors have 32. The sign of the NaN that they compute differs.
pub fn has_many_registers() -> bool {
    let infinity = core::hint::black_box(f32::INFINITY);
    !core::hint::black_box(infinity - infinity).is_sign_negative()
}

/// How many rows to multiply at a time, and the functions for that many rows and fewer
fn loops(vectors: usize, has_many_registers: bool) -> (usize, [Multiply; 6]) {
    macro_rules! loops {
        ($v:literal) => {
            [multiply::<1, $v>, multiply::<2, $v>, multiply::<3, $v>, multiply::<4, $v>, multiply::<5, $v>, multiply::<6, $v>]
        };
    }
    let all: [Multiply; 6] = match vectors {
        1 => loops!(1),
        2 => loops!(2),
        3 => loops!(3),
        _ => loops!(4),
    };
    let most = match (vectors, has_many_registers) {
        (4, false) => 2,
        (3, false) => 3,
        (2, false) => 4,
        (4 | 3, true) => 4,
        _ => 6,
    };
    (most, all)
}

#[derive(Clone, Copy, PartialEq)]
pub enum After {
    Nothing,
    Limits(f32, f32),
    Sigmoid,
    Silu,
    Gelu,
}

impl After {
    pub unsafe fn apply(self, from: *const f32, to: *mut f32, count: usize) {
        match self {
            After::Nothing => {}
            After::Limits(low, high) => {
                let (low, high) = (f32x4_splat(low), f32x4_splat(high));
                map(from, to, count, |x| f32x4_pmin(high, f32x4_pmax(low, x)))
            }
            After::Sigmoid => map(from, to, count, sigmoid),
            After::Silu => map(from, to, count, |x| f32x4_mul(x, sigmoid(x))),
            After::Gelu => map(from, to, count, gelu),
        }
    }
}

/// A product. The rows of the first matrix and of the output are in a grid of `size` rows and columns, like the pixels of a photo.
pub struct Product<'a> {
    pub left: *const f32,
    pub right: Right,
    pub output: *mut f32,
    pub size: [usize; 2],
    pub left_steps: [usize; 2],
    pub output_steps: [usize; 2],
    pub width: usize,
    /// Where the numbers of a row are: offsets and lengths
    pub parts: &'a [(usize, usize)],
    pub bias: Option<*const f32>,
    pub after: After,
}

/// Memory that every product needs for a while.
#[repr(align(64))]
pub struct Workspace([f32; COLUMNS * DEPTH]);

impl Workspace {
    pub fn new() -> Box<Workspace> {
        Box::new(Workspace([0.0; COLUMNS * DEPTH]))
    }
}

impl Product<'_> {
    /// Computes the rows of the output from `first` to `last`.
    pub unsafe fn run(&self, first: usize, last: usize, strip: &mut Workspace, has_many_registers: bool) {
        let strip = strip.0.as_mut_ptr();
        let depth: usize = self.parts.iter().map(|part| part.1).sum();
        // Blocks of the parts, with at most DEPTH numbers each
        let mut blocks: Vec<(usize, Vec<(usize, usize)>)> = vec![(0, vec![])];
        for &(mut offset, mut length) in self.parts {
            while length > 0 {
                let used: usize = blocks.last().unwrap().1.iter().map(|part| part.1).sum();
                if used == DEPTH {
                    let next = blocks.last().unwrap().0 + DEPTH;
                    blocks.push((next, vec![]));
                    continue;
                }
                let now = length.min(DEPTH - used);
                blocks.last_mut().unwrap().1.push((offset, now));
                (offset, length) = (offset + now, length - now);
            }
        }
        let limits = if let After::Limits(low, high) = self.after { Some((low, high)) } else { None };
        let mut lefts = [core::ptr::null::<f32>(); ROWS];
        let mut outputs = [core::ptr::null_mut::<f32>(); ROWS];
        let mut start_row = first;
        while start_row < last {
            let count = (last - start_row).min(ROWS);
            for row in 0..count {
                let place = [(start_row + row) / self.size[1], (start_row + row) % self.size[1]];
                lefts[row] = self.left.add(place[0] * self.left_steps[0] + place[1] * self.left_steps[1]);
                outputs[row] = self.output.add(place[0] * self.output_steps[0] + place[1] * self.output_steps[1]);
            }
            for (number, (begin, parts)) in blocks.iter().enumerate() {
                let here: usize = parts.iter().map(|part| part.1).sum();
                for column in (0..self.width).step_by(COLUMNS) {
                    let width = (self.width - column).min(COLUMNS);
                    self.right.unpack(column / COLUMNS, *begin, here, depth, width, strip);
                    let start = match (number, self.bias) {
                        (0, None) => Start::Zero,
                        (0, Some(bias)) => Start::Bias(bias.add(column)),
                        _ => Start::Output,
                    };
                    let limits = if number + 1 == blocks.len() { limits } else { None };
                    let (most, loops) = loops(width.div_ceil(4), has_many_registers);
                    let mut row = 0;
                    while row < count {
                        let now = most.min(count - row);
                        let places: [*mut f32; 6] = core::array::from_fn(|r| if r < now { outputs[row + r].add(column) } else { core::ptr::null_mut() });
                        loops[now - 1](lefts.as_ptr().add(row), parts, strip, places.as_ptr(), start, limits, width);
                        row += now;
                    }
                }
            }
            if !matches!(self.after, After::Nothing | After::Limits(..)) {
                for &output in &outputs[..count] {
                    self.after.apply(output, output, self.width);
                }
            }
            start_row += count;
        }
    }
}
