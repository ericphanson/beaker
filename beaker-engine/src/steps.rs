//! The kinds of steps. convert.py writes the same numbers in the same order.

use crate::ops::{self, Four};
use crate::product::{per_channel, product, After};
use crate::{Reader, Tiles};

/// Tiles of simple operators have at least this many numbers.
const LEAST: usize = 1 << 14;

/// Splits an operator that goes through four dimensions, in the longest one in which the output advances.
#[inline(always)]
unsafe fn split_four<const N: usize>(
    tiles: &Tiles,
    size: Four,
    steps: [Four; N],
    mut run: impl FnMut(Four, [usize; N]),
) -> bool {
    let output = steps[N - 1];
    let longest = (0..4)
        .max_by_key(|&i| if output[i] == 0 { 0 } else { size[i] })
        .unwrap();
    let others: usize = size.iter().product::<usize>() / size[longest];
    // Whole vectors in the last dimension
    let unit = if longest == 3 { 16 } else { 1 };
    if output[longest] == 0 {
        return tiles.run(1, |_| run(size, [0; N]));
    }
    tiles.split(
        size[longest].div_ceil(unit),
        LEAST.div_ceil(others * unit),
        |first, last| {
            let mut part = size;
            part[longest] = (last * unit).min(size[longest]) - first * unit;
            run(
                part,
                core::array::from_fn(|n| first * unit * steps[n][longest]),
            )
        },
    )
}

/// Runs a step. Returns false if this thread should stop.
pub unsafe fn step(kind: u32, reader: &mut Reader, tiles: &Tiles) -> bool {
    match kind {
        0 => product(reader, tiles),
        1 => {
            let size: Four = reader.array();
            let (from, to) = (reader.place(), reader.place());
            let steps = [reader.array(), reader.array()];
            split_four(tiles, size, steps, |size, [a, b]| {
                ops::copy(from.add(a), to.add(b), size, steps)
            })
        }
        2 => {
            let (kind, size) = (reader.next(), reader.array());
            let (a, b, to) = (reader.place(), reader.place(), reader.place());
            let steps = [reader.array(), reader.array(), reader.array()];
            split_four(tiles, size, steps, |size, [x, y, z]| {
                ops::combine(kind, a.add(x), b.add(y), to.add(z), size, steps)
            })
        }
        3 => {
            let (kind, size) = (reader.next(), reader.array());
            let (from, to) = (reader.place(), reader.place());
            let steps = [reader.array(), reader.array()];
            tiles.run(1, |_| ops::slow_map(kind, from, to, size, steps))
        }
        4 => {
            let after = After::read(reader);
            let (count, from, to) = (reader.next(), reader.place(), reader.place());
            tiles.split(count.div_ceil(16), LEAST / 16, |first, last| {
                after.apply(
                    from.add(16 * first),
                    to.add(16 * first),
                    (16 * last).min(count) - 16 * first,
                )
            })
        }
        5 => {
            let (lines, count, from, to) =
                (reader.next(), reader.next(), reader.place(), reader.place());
            tiles.split(lines, LEAST.div_ceil(count), |first, last| {
                (first..last).for_each(|line| {
                    ops::softmax(from.add(line * count), to.add(line * count), count)
                })
            })
        }
        6 => {
            let (lines, count, from, to) =
                (reader.next(), reader.next(), reader.place(), reader.place());
            let (scale, bias, epsilon) = (reader.place(), reader.place(), reader.number());
            tiles.split(lines, LEAST.div_ceil(count), |first, last| {
                (first..last).for_each(|line| {
                    ops::normalize(
                        from.add(line * count),
                        to.add(line * count),
                        count,
                        scale,
                        bias,
                        epsilon,
                    )
                })
            })
        }
        7 => {
            let (from, to) = (reader.weights().unwrap_unchecked(), reader.place());
            let (size, factors, step) = (reader.array(), reader.place(), reader.next());
            tiles.run(1, |_| ops::unpack(from, to, size, factors, step))
        }
        8 => per_channel(reader, tiles),
        9 => {
            let (size, to, steps, value) = (
                reader.array(),
                reader.place(),
                reader.array(),
                reader.number(),
            );
            split_four(tiles, size, [steps], |size, [at]| {
                ops::fill(to.add(at), size, steps, value)
            })
        }
        10 => {
            let [height, width, channels] = reader.array();
            let (input, output) = (reader.place(), reader.place());
            let steps: [[usize; 2]; 2] = [reader.array(), reader.array()];
            let points = reader.list();
            tiles.split(height, LEAST.div_ceil(width * channels), |first, last| {
                let (input, output) = (
                    input.add(first * steps[0][0]),
                    output.add(first * steps[1][0]),
                );
                ops::largest(
                    input,
                    output,
                    [last - first, width, channels],
                    steps,
                    points,
                )
            })
        }
        11 => {
            let (input, output) = (reader.place(), reader.place());
            let (steps, [columns_in, channels, height, width]) = (reader.array(), reader.array());
            let (rows, columns) = (reader.slice(3 * height), reader.slice(3 * width));
            tiles.split(height, LEAST.div_ceil(width * channels), |first, last| {
                ops::resize(
                    input,
                    output.add(first * steps[0]),
                    steps,
                    [columns_in, channels],
                    &rows[3 * first..3 * last],
                    columns,
                )
            })
        }
        12 => {
            let [lines, count, most] = reader.array();
            let (input, values, places) = (reader.place(), reader.place(), reader.place());
            tiles.split(lines, LEAST.div_ceil(count), |first, last| {
                for k in first..last {
                    ops::largest_first(
                        input.add(k * count),
                        count,
                        values.add(k * most),
                        places.add(k * most),
                        most,
                    );
                }
            })
        }
        13 => {
            // Copies the rows of an array whose numbers are in another array
            let (from, row, places, to) = (
                reader.place(),
                reader.next(),
                reader.place(),
                reader.place(),
            );
            let [count, step, width] = reader.array();
            tiles.run(1, |_| {
                for k in 0..count {
                    let place = *places.add(k * step) as usize;
                    core::ptr::copy_nonoverlapping(from.add(place * row), to.add(k * width), width);
                }
            })
        }
        14 => {
            let (input, picture, steps, size) = (
                reader.place(),
                reader.next(),
                reader.array(),
                reader.array(),
            );
            let (places, places_steps) = (reader.place(), reader.array::<3>());
            let (output, [pictures, count, channels]) = (reader.place(), reader.array());
            tiles.split(pictures * count, 256, |first, last| {
                for k in first..last {
                    let (i, j) = (k / count, k % count);
                    let place = places.add(i * places_steps[0] + j * places_steps[1]);
                    let (x, y) = (*place, *place.add(places_steps[2]));
                    ops::sample(
                        input.add(i * picture),
                        steps,
                        size,
                        x,
                        y,
                        output.add(k * channels),
                        channels,
                    );
                }
            })
        }
        _ => core::arch::wasm32::unreachable(),
    }
}
