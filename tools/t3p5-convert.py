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
    writer.add_string("general.t3p5.source_type", "PQ2_0")
    writer.add_string("general.t3p5.layout", "32x128-g3-nibble5")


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
    if rows.shape[0] % 32 != 0:
        raise ValueError(f"{tensor.name}: row count {rows.shape[0]} is not divisible by 32")
    src = rows.reshape(rows.shape[0], ne0 // 128, 34)
    out = np.zeros((rows.shape[0] // 32, ne0 // 128, 944), dtype=np.uint8)

    for g0 in range(0, rows.shape[0], 32):
        group = src[g0:g0 + 32]
        dst = out[g0 // 32]
        dst[:, :64] = group[:, :, :2].transpose(1, 0, 2).reshape(ne0 // 128, 64)
        codes = get_pq2_codes(group)
        if np.any(codes == 3):
            raise ValueError(f"{tensor.name}: contains non-ternary Q2 code 3")
        for sb in range(4):
            for triple in range(11):
                k = 32 * sb + 3 * triple
                trits = np.ones((src.shape[1], 32, 3), dtype=np.uint8)
                count = min(3, 32 * (sb + 1) - k)
                trits[:, :, :count] = codes[:, :, k:k + count].transpose(1, 0, 2)
                v = trits[:, :, 0] + 3 * trits[:, :, 1] + 9 * trits[:, :, 2]
                p = 64 + (sb * 11 + triple) * 20
                dst[:, p:p + 16] = (v[:, 0::2] & 15) | ((v[:, 1::2] & 15) << 4)
                for h in range(4):
                    dst[:, p + 16 + h] = np.sum(
                        ((v[:, 8*h:8*h + 8] >> 4) & 1) << np.arange(8, dtype=np.uint8), axis=1
                    ).astype(np.uint8)
    return out.reshape((*tensor.data.shape[:-1], ne0 // 512 * 118))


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
        if tensor.tensor_type == GGMLQuantizationType.PQ2_0 and rows % 32 == 0 and not keep_pq2:
            ne0 = int(tensor.shape[0])
            byte_shape = (*tensor.data.shape[:-1], ne0 // 512 * 118)
            nbytes = int(np.prod(byte_shape))
            writer.add_tensor_info(tensor.name, byte_shape, np.dtype(np.uint8), nbytes, GGMLQuantizationType.T3P5_0)
            converted.append(True)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.n_bytes, tensor.tensor_type)
            converted.append(False)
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
