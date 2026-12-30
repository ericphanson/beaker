"""Makes the matrix products of ONNX Runtime Web faster on ARM processors: faster_products.py MLAS_DIR"""

import shutil
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def replace(name, old, new):
    text = (folder / name).read_text()
    assert text.count(old) == 1, f"{name} has changed"
    (folder / name).write_text(text.replace(old, new))


replace(
    "mlasi.h",
    "return wasm_f32x4_add(wasm_f32x4_mul(Vector1, Vector2), Vector3);",
    "return wasm_f32x4_relaxed_madd(Vector1, Vector2, Vector3);",
)
kernel = "wasm_simd/SgemmKernelWasmSimd.cpp"
shutil.copy(Path(__file__).with_name("four_rows.h"), folder / "wasm_simd")
replace(kernel, '#include "mlasi.h"\n', '#include "mlasi.h"\n#include "four_rows.h"\n')
replace(
    kernel,
    "    size_t RowsHandled;\n",
    """    if (CountM >= 4) {
        MlasSgemmFourRows<ZeroMode>(A, B, C, CountK, CountN, lda, ldc, alpha);
        return 4;
    }
    size_t RowsHandled;
""",
)
