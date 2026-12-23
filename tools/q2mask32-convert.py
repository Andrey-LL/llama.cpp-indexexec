#!/usr/bin/env python3
"""Convert PQ2_0 tensors to the row-grouped Q2_MASK32_0 CUDA layout."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType  # noqa: E402


def copy_metadata(reader, writer, layout):
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)
    writer.add_string("general.q2_mask32.source_type", "PQ2_0")
    writer.add_string("general.q2_mask32.layout", layout)


def convert_tensor(tensor, layout) -> np.ndarray:
    ne0 = int(tensor.shape[0])
    rows = int(np.prod(tensor.data.shape[:-1]))
    if ne0 % 128 != 0:
        raise ValueError(f"{tensor.name}: ne0={ne0} is not divisible by 128")
    if rows % 32 != 0:
        raise ValueError(f"{tensor.name}: rows={rows} is not divisible by 32")

    nblocks = ne0 // 128
    src = tensor.data.reshape(rows, nblocks, 34)
    groups = src.reshape(rows // 32, 32, nblocks, 34).transpose(0, 2, 1, 3)
    out = np.empty((rows // 32, nblocks, 1088), dtype=np.uint8)

    # Keep each PQ2 FP16 scale byte-for-byte; it is still applied per row/group.
    out[:, :, :64] = groups[:, :, :, :2].reshape(rows // 32, nblocks, 64)

    packed = groups[:, :, :, 2:34]
    if layout == "lane4-row-major-q2-k128":
        out[:, :, 64:] = packed.reshape(rows // 32, nblocks, 1024)
        return out.reshape(tensor.data.shape)

    codes = np.empty((rows // 32, nblocks, 128, 32), dtype=np.uint32)
    for k in range(128):
        codes[:, :, k, :] = ((packed[:, :, :, k // 4] >> (2 * (k & 3))) & 3).transpose(0, 1, 2)

    bit = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, None, None, :]
    masks = np.empty((rows // 32, nblocks, 128, 2), dtype=np.uint32)
    masks[:, :, :, 0] = np.sum((codes & 1) * bit, axis=3, dtype=np.uint32)
    masks[:, :, :, 1] = np.sum(((codes >> 1) & 1) * bit, axis=3, dtype=np.uint32)
    out[:, :, 64:] = masks.view(np.uint8).reshape(rows // 32, nblocks, 1024)
    return out.reshape(tensor.data.shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=("mask32", "lane4"), default="mask32")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")

    reader = GGUFReader(args.input, "r")
    writer = GGUFWriter(args.output, "qwen3", endianess=reader.endianess)
    layout = "32-row-grouped-mask0-mask1-k128" if args.layout == "mask32" else "lane4-row-major-q2-k128"
    copy_metadata(reader, writer, layout)
    converted = []
    for tensor in reader.tensors:
        rows = int(np.prod(tensor.data.shape[:-1]))
        keep_source = tensor.name in {"token_embd.weight", "output.weight"}
        change = (tensor.tensor_type == GGMLQuantizationType.PQ2_0 and
                  int(tensor.shape[0]) % 128 == 0 and rows % 32 == 0 and not keep_source)
        if change:
            writer.add_tensor_info(tensor.name, tensor.data.shape, np.dtype(np.uint8),
                                   tensor.n_bytes, GGMLQuantizationType.Q2_MASK32_0)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                   tensor.n_bytes, tensor.tensor_type)
        converted.append(change)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for index, (tensor, change) in enumerate(zip(reader.tensors, converted), 1):
        data = convert_tensor(tensor, layout) if change else tensor.data
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        label = "mask32" if change else "kept"
        print(f"[{index}/{len(reader.tensors)}] {tensor.name}: {label} {tensor.n_bytes} -> {data.nbytes}", flush=True)
    writer.close()
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
