#!/usr/bin/env python3
"""Explicitly retype an STQ1_0 GGUF whose tensor IDs collide with NVFP4.

The tool changes only GGUF tensor type IDs and general.file_type. It does not
rewrite or inspect tensor payloads. The caller must explicitly select this
source packing; the GGUF type ID and packed-code histogram are not evidence of
the mathematical format.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_TYPE_UINT32 = 4
SOURCE_TYPE_NVFP4_ID = 40
TARGET_TYPE_STQ1_0_ID = 150
SOURCE_FILE_TYPE = 39
TARGET_FILE_TYPE = 134
STQ1_BLOCK_ITEMS = 256
STQ1_BLOCK_BYTES = 42


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    dtype: int
    dtype_pos: int
    offset: int
    nbytes: int = 0


def read_exact(f, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return data


def read_u32(f) -> int:
    return struct.unpack("<I", read_exact(f, 4))[0]


def read_u64(f) -> int:
    return struct.unpack("<Q", read_exact(f, 8))[0]


def read_string(f) -> str:
    size = read_u64(f)
    return read_exact(f, size).decode("utf-8")


def skip_value(f, value_type: int) -> int | str:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
             7: 1, 10: 8, 11: 8, 12: 8}
    if value_type in fixed:
        raw = read_exact(f, fixed[value_type])
        if value_type == 4:
            return struct.unpack("<I", raw)[0]
        return 0
    if value_type == 8:
        return read_string(f)
    if value_type == 9:
        element_type = read_u32(f)
        count = read_u64(f)
        for _ in range(count):
            skip_value(f, element_type)
        return 0
    raise ValueError(f"unsupported GGUF metadata value type {value_type}")


def parse_header(path: Path):
    with path.open("rb") as f:
        if read_exact(f, 4) != GGUF_MAGIC:
            raise ValueError("input is not a GGUF file")
        version = read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        tensor_count = read_u64(f)
        metadata_count = read_u64(f)
        alignment = 32
        file_type_pos = None
        file_type_value = None
        for _ in range(metadata_count):
            key = read_string(f)
            value_type_pos = f.tell()
            value_type = read_u32(f)
            value_pos = f.tell()
            value = skip_value(f, value_type)
            if key == "general.alignment" and value_type == GGUF_TYPE_UINT32:
                alignment = int(value)
            if key == "general.file_type" and value_type == GGUF_TYPE_UINT32:
                file_type_pos = value_pos
                file_type_value = int(value)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = read_string(f)
            ndim = read_u32(f)
            if ndim < 1 or ndim > 4:
                raise ValueError(f"unsupported tensor dimensionality for {name}")
            dims = tuple(read_u64(f) for _ in range(ndim))
            dtype_pos = f.tell()
            dtype = read_u32(f)
            offset = read_u64(f)
            tensors.append(TensorInfo(name, dims, dtype, dtype_pos, offset))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment
    return version, alignment, file_type_pos, file_type_value, data_start, tensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-format", choices=("sherry-stq1-0",), required=True,
                        help="explicitly select the source block packing")
    args = parser.parse_args()
    src = args.input.resolve(strict=True)
    dst = args.output.resolve()
    if src == dst or dst.exists():
        raise SystemExit("output must be a new file separate from the input")

    _, alignment, file_type_pos, file_type, data_start, tensors = parse_header(src)
    if file_type_pos is None or file_type != SOURCE_FILE_TYPE:
        raise SystemExit("source general.file_type does not match the expected STQ1 import contract")

    candidates = [t for t in tensors if t.dtype == SOURCE_TYPE_NVFP4_ID]
    if not candidates:
        raise SystemExit("no source tensors use the explicitly selected source type ID")

    file_size = src.stat().st_size
    ordered_offsets = sorted(t.offset for t in tensors)
    next_offset = {offset: (ordered_offsets[i + 1] if i + 1 < len(ordered_offsets) else None)
                   for i, offset in enumerate(ordered_offsets)}
    for tensor in tensors:
        block_items, block_bytes = (STQ1_BLOCK_ITEMS, STQ1_BLOCK_BYTES) if tensor.dtype == SOURCE_TYPE_NVFP4_ID else (1, 0)
        elements = 1
        for dim in tensor.dims:
            elements *= dim
        if tensor.dtype == SOURCE_TYPE_NVFP4_ID and tensor.dims[0] % block_items:
            raise SystemExit(f"tensor {tensor.name} does not satisfy the selected STQ1_0 K-block geometry")
        tensor.nbytes = elements // block_items * block_bytes if block_bytes else 0
        if tensor.dtype == SOURCE_TYPE_NVFP4_ID:
            end = data_start + tensor.offset + tensor.nbytes
            boundary = next_offset[tensor.offset]
            if end > file_size or (boundary is not None and tensor.offset + tensor.nbytes > boundary):
                raise SystemExit(f"tensor {tensor.name} STQ1_0 byte extent overlaps or exceeds the GGUF payload")

    # Preserve the original bytes and offsets. Only the explicit format IDs
    # change, so payload transfer and quantized values are bit-identical.
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        for tensor in candidates:
            f.seek(tensor.dtype_pos)
            f.write(struct.pack("<I", TARGET_TYPE_STQ1_0_ID))
        f.seek(file_type_pos)
        f.write(struct.pack("<I", TARGET_FILE_TYPE))
        f.flush()
        os.fsync(f.fileno())

    print(f"retyped {len(candidates)} tensors as STQ1_0; payload bytes unchanged; alignment={alignment}")


if __name__ == "__main__":
    main()
