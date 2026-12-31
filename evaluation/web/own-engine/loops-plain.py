"""Compiles inner loops for matrix products to WebAssembly, to choose the one in beaker-gui/web/ort/products.cpp:

    python3 loops.py WORK_DIR && node loops.mjs WORK_DIR

Each loop multiplies some rows of A by a strip of B, which is packed in rows of 16 values. The loops differ in the number of rows
and columns, in how many steps they do at a time, and in whether they multiply and add with one instruction ("fused", which
needs relaxed SIMD).
"""

import json
import subprocess
import sys  # temporary copy of ../models/loops.py, only without fused arithmetic
from pathlib import Path

SIZES = [
    (2, 16),
    (3, 16),
    (4, 16),
    (5, 16),
    (6, 16),
    (3, 12),
    (4, 12),
    (4, 8),
    (5, 8),
    (6, 8),
    (8, 8),
]
LOOPS = [
    (*size, steps, is_fused)
    for size in SIZES
    for steps in (1, 2)
    for is_fused in (False,)
]
HEAD = """use core::arch::wasm32::*;
const LDA: usize = 512;
const LDC: usize = 64;
type Loop = unsafe fn(*const f32, *const f32, *mut f32, usize);
#[repr(align(64))] struct Memory([f32; 1 << 20]);
static mut MEMORY: Memory = Memory([0.0; 1 << 20]);

/// Returns the number of multiplications.
#[no_mangle] pub unsafe extern "C" fn run(which: usize, rounds: u32) -> f64 {
    let a = &raw mut MEMORY.0 as *mut f32;
    let (b, c) = (a.add(LDA * 64), a.add(LDA * 64 + 16 * 256 * 24));
    let (multiply, rows, columns) = ALL[which];
    let mut count = 0.0;
    for _ in 0..rounds { for strip in 0..12 { for column in (0..=16 - columns).step_by(columns) { for row in (0..=24 - rows).step_by(rows) {
        multiply(a.add(row * LDA), b.add(strip * 16 * 256 + column), c.add(row * LDC + column), 256);
        count += (rows * columns * 256) as f64;
    } } } }
    count
}
"""


def loop(number, rows, columns, steps, is_fused):
    vectors = range(columns // 4)
    yield '#[target_feature(enable = "relaxed-simd")]'
    yield f"unsafe fn loop{number}(mut a: *const f32, mut b: *const f32, c: *mut f32, depth: usize) {{"
    yield from (
        f"let mut s{i}_{j} = f32x4_splat(0.0);" for i in range(rows) for j in vectors
    )
    yield f"for _ in 0..depth / {steps} {{"
    for step in range(steps):
        yield from (
            f"let b{j} = v128_load(b.add({16 * step + 4 * j}) as *const v128);"
            for j in vectors
        )
        for i in range(rows):
            yield f"let x = v128_load32_splat(a.add({i} * LDA + {step}) as *const u32);"
            for j in vectors:
                fused = f"f32x4_relaxed_madd(b{j}, x, s{i}_{j})"
                yield f"s{i}_{j} = {fused if is_fused else f'f32x4_add(f32x4_mul(b{j}, x), s{i}_{j})'};"
    yield f"a = a.add({steps}); b = b.add({16 * steps}); }}"
    for i in range(rows):
        for j in vectors:
            yield f"let p = c.add({i} * LDC + {4 * j}) as *mut v128; v128_store(p, f32x4_add(v128_load(p), s{i}_{j}));"
    yield "}"


folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
table = ", ".join(
    f"(loop{k}, {rows}, {columns})" for k, (rows, columns, *_) in enumerate(LOOPS)
)
code = [HEAD, f"static ALL: [(Loop, usize, usize); {len(LOOPS)}] = [{table}];"]
for k, described in enumerate(LOOPS):
    code += loop(k, *described)
(folder / "loops.rs").write_text("\n".join(code))
names = [f"{r} x {c}, {s} at a time{', fused' if f else ''}" for r, c, s, f in LOOPS]
(folder / "loops.json").write_text(json.dumps(names))
options = "--edition=2021 --target=wasm32-unknown-unknown --crate-type=cdylib -Awarnings -Copt-level=3 -Ctarget-feature=+simd128"
subprocess.run(
    ["rustc", *options.split(), folder / "loops.rs", "-o", folder / "loops.wasm"],
    check=True,
)
