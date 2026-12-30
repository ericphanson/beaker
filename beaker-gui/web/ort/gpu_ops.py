"""Leaves operators out of ONNX Runtime's GPU backend, for which it has no option: gpu_ops.py ORT_SOURCE OPS_CONFIG

Removes the lines of all other operators from the tables of kernels. The linker then drops their code.
"""

import re
import sys
from pathlib import Path

source, config = map(Path, sys.argv[1:])
lines = [line for line in config.read_text().splitlines() if line[0] not in "#!"]
needed = {op for line in lines for op in line.split(";")[2].split(",")}
needed |= {"MemcpyFromHost", "MemcpyToHost"}
folder = source / "onnxruntime"
for name in (
    "core/providers/webgpu/webgpu_execution_provider.cc",
    "contrib_ops/webgpu/webgpu_contrib_kernels.cc",
):
    path = folder / name
    before, start, rest = path.read_text().partition(
        "build_kernel_create_info_function_table[] = {"
    )
    table, end, after = rest.partition("};")
    kept, dropped = [], 0
    for line in table.splitlines(keepends=True):
        op = re.search(r"(\w+)\)[,>]", line)
        if op and "<void>" not in line and op[1] not in needed:
            dropped += 1
            continue
        kept.append(line)
    print(f"{name}: {dropped} of {len(table.splitlines())} lines dropped")
    path.write_text(before + start + "".join(kept) + end + after)
