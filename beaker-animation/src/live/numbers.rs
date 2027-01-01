//! Whole numbers in few bytes. Most of the numbers in a [live](super) scene are small, and often as small as the last ones, so an
//! adaptive range coder stores each of them in as few bits as it is surprising. The opposite, which has to fit to this, is `reader`
//! in `player.js`.

/// How many numbers of bits are told apart by how large the last two numbers were.
const NEAR: usize = 8;
/// The longest number has one bit less than this.
const LONG: usize = 24;
/// Where the chances of the signs begin in a set, and those of the bits below the first one.
const SIGNS: usize = NEAR * LONG;
const BITS: usize = SIGNS + 3;
/// Chances are parts of this. A chance goes this far to what has come: a part of 1 / 2^5.
const WHOLE: u32 = 1 << 12;
const LEARNS: u32 = 5;

/// What the numbers are about. Each kind has its own chances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sort {
    Counts,
    Corners,
    Places,
    Shapes,
    Curves,
}

#[derive(Debug, Clone)]
struct Set {
    /// How likely each bit is 0.
    chances: Vec<u32>,
    /// The lengths of the last two numbers, and the sign of the last one.
    last: [usize; 2],
    sign: usize,
}

pub(super) struct Writer {
    bytes: Vec<u8>,
    low: u64,
    range: u32,
    /// The last byte waits, as a carry can still change it, and so do all the bytes after it that are 255.
    waits: u8,
    count: usize,
    sets: [Set; 5],
}

impl Writer {
    pub fn new() -> Self {
        let set = Set {
            chances: vec![WHOLE / 2; BITS + LONG * LONG],
            last: [0; 2],
            sign: 0,
        };
        Self {
            bytes: Vec::new(),
            low: 0,
            range: u32::MAX,
            waits: 0,
            count: 1,
            sets: [(); 5].map(|()| set.clone()),
        }
    }

    pub fn number(&mut self, sort: Sort, number: i32) {
        let set = sort as usize;
        let size = number.unsigned_abs();
        let long = (u32::BITS - size.leading_zeros()) as usize;
        debug_assert!(long < LONG);
        let Set { last, sign, .. } = self.sets[set];
        let near = (last[0] + last[1]).div_ceil(2).min(NEAR - 1);
        for k in 0..long {
            self.bit(set, near * LONG + k, true);
        }
        self.bit(set, near * LONG + long, false);
        for k in (0..long.saturating_sub(1)).rev() {
            self.bit(set, BITS + long * LONG + k, size >> k & 1 == 1);
        }
        if long > 0 {
            self.bit(set, SIGNS + sign, number < 0);
            self.sets[set].sign = if number < 0 { 2 } else { 1 };
        }
        self.sets[set].last = [long, last[0]];
    }

    /// A count or a position, which is never negative.
    pub fn count(&mut self, count: usize) {
        self.number(Sort::Counts, count as i32);
    }

    /// Numbers that follow each other smoothly: only what differs from a guess is stored. The guess is 0, the last number, or what a
    /// line through the last two numbers leads to, whichever is best for all of them.
    pub fn row(&mut self, sort: Sort, row: &[i32]) {
        let off = |order: usize| {
            let off = |k: usize| {
                let at = |back: usize| k.checked_sub(back).map_or(0, |k| row[k]);
                row[k] - [0, at(1), 2 * at(1) - at(2)][order]
            };
            Vec::from_iter((0..row.len()).map(off))
        };
        let bits = |off: &Vec<i32>| {
            let long = off
                .iter()
                .map(|off| 32 - off.unsigned_abs().leading_zeros());
            long.sum::<u32>()
        };
        let all = [0, 1, 2].map(off);
        let order = (0..3).min_by_key(|&order| bits(&all[order])).unwrap_or(0);
        self.count(order);
        for number in &all[order] {
            self.number(sort, *number);
        }
    }

    fn bit(&mut self, set: usize, at: usize, bit: bool) {
        let chance = &mut self.sets[set].chances[at];
        let bound = (self.range >> 12) * *chance;
        if bit {
            self.low += u64::from(bound);
            self.range -= bound;
            *chance -= *chance >> LEARNS;
        } else {
            self.range = bound;
            *chance += (WHOLE - *chance) >> LEARNS;
        }
        while self.range < 1 << 24 {
            self.range <<= 8;
            self.shift();
        }
    }

    fn shift(&mut self) {
        if self.low < 0xff00_0000 || self.low > u64::from(u32::MAX) {
            let carry = (self.low >> 32) as u8;
            self.bytes.push(self.waits.wrapping_add(carry));
            let others = std::iter::repeat_n(0xff_u8.wrapping_add(carry), self.count - 1);
            self.bytes.extend(others);
            self.count = 0;
            self.waits = (self.low >> 24) as u8;
        }
        self.count += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }

    pub fn finish(mut self) -> Vec<u8> {
        (0..5).for_each(|_| self.shift());
        self.bytes
    }
}
