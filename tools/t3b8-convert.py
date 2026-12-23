#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType  # noqa: E402


def copy_metadata(reader: GGUFReader, writer: GGUFWriter) -> None:
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)
    writer.add_string("general.t3b8.source_type", "PQ2_0")
    writer.add_string("general.t3b8.layout", "128-row-lane-major-g3-byte")


def get_pq2_codes(blocks: np.ndarray) -> np.ndarray:
    packed = blocks[..., 2:34]
    codes = np.empty((*packed.shape[:-1], 128), dtype=np.uint8)
    for shift in (0, 2, 4, 6):
        codes[..., shift // 2::4] = (packed >> shift) & 3
    return codes


def convert_pq2_tensor(tensor) -> np.ndarray:
    ne0 = int(tensor.shape[0])
    if ne0 % 512 != 0:
        raise ValueError(f"{tensor.name}: ne0={ne0} is not divisible by 512")
    row_bytes = ne0 // 128 * 34
    rows = tensor.data.reshape(-1, row_bytes)
    if rows.shape[0] % 128 != 0:
        raise ValueError(f"{tensor.name}: row count {rows.shape[0]} is not divisible by 128")
    src = rows.reshape(rows.shape[0], ne0 // 128, 34)
    out = np.zeros((rows.shape[0] // 128, ne0 // 128, 5888), dtype=np.uint8)

    for g0 in range(0, rows.shape[0], 128):
        group = src[g0:g0 + 128]
        dst = out[g0 // 128]
        dst[:, :256] = group[:, :, :2].transpose(1, 0, 2).reshape(ne0 // 128, 256)
        codes = get_pq2_codes(group)
        if np.any(codes == 3):
            raise ValueError(f"{tensor.name}: contains non-ternary Q2 code 3")
        for sb in range(4):
            for triple in range(11):
                k = 32 * sb + 3 * triple
                trits = np.ones((src.shape[1], 128, 3), dtype=np.uint8)
                count = min(3, 32 * (sb + 1) - k)
                trits[:, :, :count] = codes[:, :, k:k + count].transpose(1, 0, 2)
                values = trits[:, :, 0] + 3 * trits[:, :, 1] + 9 * trits[:, :, 2]
                lane_major = values.reshape(src.shape[1], 4, 32).transpose(0, 2, 1).reshape(src.shape[1], 128)
                p = 256 + (sb * 11 + triple) * 128
                dst[:, p:p + 128] = lane_major
    return out.reshape((*tensor.data.shape[:-1], ne0 // 512 * 184))


def main() -> None:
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
        keep_pq2 = tensor.name in {"token_embd.weight", "output.weight"}
        change = tensor.tensor_type == GGMLQuantizationType.PQ2_0 and rows % 128 == 0 and not keep_pq2
        if change:
            ne0 = int(tensor.shape[0])
            byte_shape = (*tensor.data.shape[:-1], ne0 // 512 * 184)
            nbytes = int(np.prod(byte_shape))
            writer.add_tensor_info(tensor.name, byte_shape, np.dtype(np.uint8), nbytes, GGMLQuantizationType.T3B8_0)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)
        converted.append(change)
        total_out += writer.tensors[-1][tensor.name].nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for index, (tensor, change) in enumerate(zip(reader.tensors, converted), 1):
        data = convert_pq2_tensor(tensor) if change else tensor.data
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        print(f"[{index}/{len(reader.tensors)}] {tensor.name}: {tensor.n_bytes} -> {data.nbytes}", flush=True)
    writer.close()
    print(f"wrote {args.output} ({total_out} tensor bytes)")


if __name__ == "__main__":
    main()
