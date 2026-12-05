#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType  # noqa: E402


def copy_metadata(reader, writer):
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)
    writer.add_string("general.t3p20.source_type", "PQ2_0")
    writer.add_string("general.t3p20.layout", "128-row-lane-major-g3-packed20")


def get_codes(blocks):
    packed = blocks[..., 2:34]
    codes = np.empty((*packed.shape[:-1], 128), dtype=np.uint8)
    for shift in (0, 2, 4, 6):
        codes[..., shift // 2::4] = (packed >> shift) & 3
    return codes


def convert_tensor(tensor):
    ne0 = int(tensor.shape[0])
    if ne0 % 512 != 0:
        raise ValueError(f"{tensor.name}: ne0={ne0} is not divisible by 512")
    row_bytes = ne0 // 128 * 34
    rows = tensor.data.reshape(-1, row_bytes)
    if rows.shape[0] % 128 != 0:
        raise ValueError(f"{tensor.name}: row count {rows.shape[0]} is not divisible by 128")
    src = rows.reshape(rows.shape[0], ne0 // 128, 34)
    out = np.zeros((rows.shape[0] // 128, ne0 // 128, 4480), dtype=np.uint8)
    for g0 in range(0, rows.shape[0], 128):
        group = src[g0:g0 + 128]
        dst = out[g0 // 128]
        dst[:, :256] = group[:, :, :2].transpose(1, 0, 2).reshape(ne0 // 128, 256)
        codes = get_codes(group)
        if np.any(codes == 3):
            raise ValueError(f"{tensor.name}: contains non-ternary Q2 code 3")
        for sb in range(4):
            for triple in range(11):
                k = 32 * sb + 3 * triple
                count = min(3, 32 * (sb + 1) - k)
                trits = np.ones((src.shape[1], 128, 3), dtype=np.uint8)
                trits[:, :, :count] = codes[:, :, k:k + count].transpose(1, 0, 2)
                values = trits[:, :, 0] + 3 * trits[:, :, 1] + 9 * trits[:, :, 2]
                lane_major = values.reshape(src.shape[1], 4, 32).transpose(0, 2, 1).reshape(src.shape[1], 128)
                packed = np.zeros((src.shape[1], 96), dtype=np.uint8)
                for lane in range(32):
                    word = lane_major[:, 4*lane + 0].astype(np.uint32)
                    word |= lane_major[:, 4*lane + 1].astype(np.uint32) << 5
                    word |= lane_major[:, 4*lane + 2].astype(np.uint32) << 10
                    word |= lane_major[:, 4*lane + 3].astype(np.uint32) << 15
                    packed[:, 3*lane + 0] = word & 255
                    packed[:, 3*lane + 1] = (word >> 8) & 255
                    packed[:, 3*lane + 2] = (word >> 16) & 255
                dst[:, 256 + (sb * 11 + triple) * 96:256 + (sb * 11 + triple + 1) * 96] = packed
    return out.reshape((*tensor.data.shape[:-1], ne0 // 512 * 140))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    reader = GGUFReader(args.input, "r")
    writer = GGUFWriter(args.output, "qwen3", endianess=reader.endianess)
    copy_metadata(reader, writer)
    converted = []
    total_out = 0
    for tensor in reader.tensors:
        rows = int(np.prod(tensor.data.shape[:-1]))
        # Keep embeddings/output in the source format, matching T3B8/T3P5.
        # The custom kernel is intended for the regular projection matrices.
        keep_pq2 = tensor.name in {"token_embd.weight", "output.weight"}
        change = tensor.tensor_type == GGMLQuantizationType.PQ2_0 and rows % 128 == 0 and not keep_pq2
        if change:
            ne0 = int(tensor.shape[0])
            byte_shape = (*tensor.data.shape[:-1], ne0 // 512 * 140)
            writer.add_tensor_info(tensor.name, byte_shape, np.dtype(np.uint8), int(np.prod(byte_shape)), GGMLQuantizationType.T3P20_0)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)
        converted.append(change)
        total_out += writer.tensors[-1][tensor.name].nbytes
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for index, (tensor, change) in enumerate(zip(reader.tensors, converted), 1):
        data = convert_tensor(tensor) if change else tensor.data
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        print(f"[{index}/{len(reader.tensors)}] {tensor.name}: {tensor.n_bytes} -> {data.nbytes}", flush=True)
    writer.close()
    print(f"wrote {args.output} ({total_out} tensor bytes)")


if __name__ == "__main__":
    main()
