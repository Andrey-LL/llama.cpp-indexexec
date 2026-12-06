#!/usr/bin/env python3
"""Synthetic end-to-end checks for the standalone ternary GGUF converter."""

from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))

try:
    import numpy as np
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
    from gguf.quants import quantize
except ImportError as exc:
    print(f"SKIP converter fixture: Python GGUF dependencies unavailable: {exc}")
    raise SystemExit(77)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(path: Path, *, i2s_scale: float = 0.5) -> None:
    writer = GGUFWriter(path, "llama")
    writer.add_block_count(1)

    # TQ2_0's four code points are supplied explicitly by the model contract
    # when the converter is invoked; this fixture uses only codes 0, 1, and 2.
    tq2 = quantize(
        np.linspace(-1.0, 1.0, 2 * 33 * 512, dtype=np.float32).reshape(2, 33, 512),
        Q.TQ2_0,
    )
    writer.add_tensor("blk.0.ffn_up.weight", tq2, raw_dtype=Q.TQ2_0)
    tq1 = quantize(
        np.linspace(-1.0, 1.0, 512, dtype=np.float32).reshape(1, 512),
        Q.TQ1_0,
    )
    writer.add_tensor("blk.0.ffn_down.weight", tq1, raw_dtype=Q.TQ1_0)

    # Selector zero maps to one valid structural state; d=0.5 is FP16 exact.
    stq1 = np.zeros(42, dtype=np.int8)
    stq_bytes = stq1.view(np.uint8)
    for group in range(64):
        state = group % 32
        stq_bytes[group // 2] |= np.uint8((state & 15) << (4 * (group & 1)))
        stq_bytes[32 + group // 8] |= np.uint8(((state >> 4) & 1) << (group & 7))
    stq_bytes[40:42] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
    writer.add_tensor("blk.0.attn_v.weight", stq1, raw_shape=(1, 256), raw_dtype=Q.STQ1_0)

    i2s = np.zeros(256 // 4 + 32, dtype=np.int8)
    i2s[256 // 4 : 256 // 4 + 4] = np.frombuffer(
        np.float32(i2s_scale).tobytes(), dtype=np.int8
    )
    writer.add_tensor(
        "blk.0.ffn_gate.weight", i2s, raw_shape=(1, 256), raw_dtype=Q.I2_S
    )

    i2v4 = np.zeros(256 // 4, dtype=np.int8)
    writer.add_tensor(
        "blk.0.attn_q.weight", i2v4, raw_shape=(1, 256), raw_dtype=Q.I2_V_4
    )

    # Legacy Pair-v6 source: a complete output tile has contiguous code and
    # scale planes. The converter reads it only as input and emits Mask32.
    pair_v6 = np.zeros(32 * (256 // 4) + 32 * 2, dtype=np.int8)
    pair_bytes = pair_v6.view(np.uint8)
    for lane in range(32):
        struct.pack_into("<e", pair_bytes, 32 * (256 // 4) + lane * 2, 0.5)
    writer.add_tensor(
        "blk.0.attn_k.weight", pair_v6,
        raw_shape=(32, 256), raw_dtype=Q.IDXEXEC_RESERVED_152,
    )
    writer.add_tensor("output_norm.weight", np.ones((8,), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test-idxexec-convert.py CONVERTER", file=sys.stderr)
        return 2
    converter = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="idxexec-convert-test-") as temp:
        root = Path(temp)
        source = root / "source.gguf"
        output = root / "mask32.gguf"
        write_fixture(source)
        source_hash = sha256(source)

        missing_map = root / "missing-map.gguf"
        result = subprocess.run([str(converter), "--strict-native", str(source), str(missing_map)])
        assert result.returncode != 0 and not missing_map.exists(), "strict mode accepted a missing TQ2 map"
        subprocess.run(
            [str(converter), "--strict-native", str(source), str(output), "--tq2-code-map", "n0p0"],
            check=True,
        )
        subprocess.run(
            [
                str(converter), "--verify", str(source), str(output),
                "--tq2-code-map", "n0p0",
            ],
            check=True,
        )
        assert sha256(source) == source_hash, "converter modified the source GGUF"

        source_tensors = {tensor.name: tensor for tensor in GGUFReader(source).tensors}
        converted = {tensor.name: tensor for tensor in GGUFReader(output).tensors}
        expected = {
            "blk.0.ffn_up.weight": (int(Q.IDXEXEC_MASK32), 4 * 4224),  # E=2, N=33 partial tiles.
            "blk.0.ffn_down.weight": (int(Q.IDXEXEC_MASK32), 4224),
            "blk.0.ffn_gate.weight": (int(Q.IDXEXEC_MASK32), 2112),
            "blk.0.attn_q.weight": (int(Q.IDXEXEC_MASK32), 2112),
            "blk.0.attn_k.weight": (int(Q.IDXEXEC_MASK32), 2112),
            "blk.0.attn_v.weight": (int(Q.IDXEXEC_STRUCT32), 2112),
        }
        for name, (type_id, size) in expected.items():
            tensor = converted[name]
            assert int(tensor.tensor_type) == type_id, name
            assert tensor.n_bytes == size, (name, tensor.n_bytes, size)
        assert int(converted["output_norm.weight"].tensor_type) == int(Q.F32)

        # Independently unpack the TQ2_0 source contract and compare every
        # converted quartet code and FP16 scale, including the N=33 tail tile.
        source_q2 = np.asarray(source_tensors["blk.0.ffn_up.weight"].data).reshape(-1)
        mask_q2 = np.asarray(converted["blk.0.ffn_up.weight"].data).reshape(-1)
        experts, outputs, k_size = 2, 33, 512
        tiles = (outputs + 31) // 32
        bytes_per_tile = (k_size // 4) * 32
        q2_code_bytes = experts * tiles * bytes_per_tile
        code_to_trit = (-1, 0, 1, 0)
        for expert in range(experts):
            for output_row in range(outputs):
                source_row = expert * outputs + output_row
                for k in range(k_size):
                    block = source_q2[source_row * 132 + (k // 256) * 66 : source_row * 132 + (k // 256 + 1) * 66]
                    within = k % 256
                    source_byte = block[(within // 128) * 32 + (within % 32)]
                    code = (int(source_byte) >> (((within // 32) % 4) * 2)) & 3
                    trit = code_to_trit[code]
                    target_offset = (
                        (expert * tiles + output_row // 32) * bytes_per_tile
                        + (k // 4) * 32
                        + output_row % 32
                    )
                    masks = int(mask_q2[target_offset])
                    bit = 1 << (k % 4)
                    decoded = 1 if masks & bit else (-1 if masks & (bit << 4) else 0)
                    assert decoded == trit, (expert, output_row, k, decoded, trit)
                for block_index in range(k_size // 256):
                    target_scale_offset = q2_code_bytes + (
                        (expert * tiles + output_row // 32) * (k_size // 256) + block_index
                    ) * 64 + (output_row % 32) * 2
                    source_scale_offset = source_row * 132 + block_index * 66 + 64
                    assert bytes(mask_q2[target_scale_offset : target_scale_offset + 2]) == bytes(
                        source_q2[source_scale_offset : source_scale_offset + 2]
                    )

        # Independently decode TQ1_0's wrapped base-3 digit layout for its
        # single-row fixture and compare every Mask32 trit and source scale.
        source_tq1 = np.asarray(source_tensors["blk.0.ffn_down.weight"].data).reshape(-1)
        mask_tq1 = np.asarray(converted["blk.0.ffn_down.weight"].data).reshape(-1)
        powers_of_three = (1, 3, 9, 27, 81)
        for k in range(512):
            block_offset = (k // 256) * 54
            within = k % 256
            if within < 160:
                digit, code = within // 32, int(source_tq1[block_offset + within % 32])
            elif within < 240:
                block_within = within - 160
                digit, code = block_within // 16, int(source_tq1[block_offset + 32 + block_within % 16])
            else:
                block_within = within - 240
                digit, code = block_within // 4, int(source_tq1[block_offset + 48 + block_within % 4])
            trit = (((code * powers_of_three[digit]) & 0xFF) * 3 >> 8) - 1
            masks = int(mask_tq1[(k // 4) * 32])
            bit = 1 << (k % 4)
            decoded = 1 if masks & bit else (-1 if masks & (bit << 4) else 0)
            assert decoded == trit, (k, decoded, trit)
        for block_index in range(2):
            target_scale_offset = 4096 + block_index * 64
            source_scale_offset = block_index * 54 + 52
            assert bytes(mask_tq1[target_scale_offset : target_scale_offset + 2]) == bytes(
                source_tq1[source_scale_offset : source_scale_offset + 2]
            )

        # Struct32 groups are physically interleaved by K. Verify all 64
        # output codes by decoding each source STQ1_0 selector independently.
        source_stq = np.asarray(source_tensors["blk.0.attn_v.weight"].data).reshape(-1).view(np.uint8)
        struct = np.asarray(converted["blk.0.attn_v.weight"].data).reshape(-1).view(np.uint8)
        codebook = (0xA9, 0x89, 0x29, 0x09, 0xA6, 0x86, 0x26, 0x06,
                    0x9A, 0x92, 0x1A, 0x12, 0x6A, 0x62, 0x4A, 0x42,
                    0x01, 0x21, 0x81, 0xA1, 0x04, 0x24, 0x84, 0xA4,
                    0x10, 0x18, 0x90, 0x98, 0x40, 0x48, 0x60, 0x68)
        for group in range(64):
            state = ((int(source_stq[group // 2]) >> (4 * (group & 1))) & 15)
            state |= ((int(source_stq[32 + group // 8]) >> (group & 7)) & 1) << 4
            decoded = [((codebook[state] >> (2 * lane)) & 3) - 1 for lane in range(4)]
            zero = decoded.index(0)
            signs = [int(value > 0) for value in decoded if value != 0]
            canonical = zero * 4 + ((signs[1] ^ signs[0]) << 1) + (signs[2] ^ signs[0])
            expected_code = canonical | (0 if signs[0] else 16)
            assert int(struct[group * 32]) == expected_code, (group, decoded, int(struct[group * 32]), expected_code)
        assert bytes(struct[2048:2050]) == bytes(source_stq[40:42])

        # The two I2 formats have simple all-zero fixtures: code zero is -1,
        # while I2_V4's implicit scale is one and I2_S carries an exact 0.5.
        assert int(np.asarray(converted["blk.0.ffn_gate.weight"].data).reshape(-1)[0]) == 0xF0
        assert bytes(np.asarray(converted["blk.0.ffn_gate.weight"].data).reshape(-1)[2048:2050]) == bytes.fromhex("0038")
        assert int(np.asarray(converted["blk.0.attn_q.weight"].data).reshape(-1)[0]) == 0xF0
        assert bytes(np.asarray(converted["blk.0.attn_q.weight"].data).reshape(-1)[2048:2050]) == bytes.fromhex("003c")

        inexact_source = root / "inexact-i2s.gguf"
        rejected_output = root / "must-not-exist.gguf"
        write_fixture(inexact_source, i2s_scale=0.1)
        inexact_source_hash = sha256(inexact_source)
        strict_rejected = root / "strict-inexact.gguf"
        strict_result = subprocess.run([str(converter), "--strict-native", str(inexact_source),
                                        str(strict_rejected), "--tq2-code-map", "n0p0"])
        assert strict_result.returncode != 0 and not strict_rejected.exists(), "strict mode accepted inexact I2_S"
        result = subprocess.run(
            [
                str(converter), str(inexact_source), str(rejected_output),
                "--tq2-code-map", "n0p0",
            ],
            check=True,
        )
        preserved = {tensor.name: tensor for tensor in GGUFReader(rejected_output).tensors}
        assert sha256(inexact_source) == inexact_source_hash
        assert int(preserved["blk.0.ffn_gate.weight"].tensor_type) == int(Q.I2_S)
        assert int(preserved["blk.0.ffn_up.weight"].tensor_type) == int(Q.IDXEXEC_MASK32)
        assert int(preserved["blk.0.attn_v.weight"].tensor_type) == int(Q.IDXEXEC_STRUCT32)
        subprocess.run(
            [
                str(converter), "--verify", str(inexact_source), str(rejected_output),
                "--tq2-code-map", "n0p0",
            ],
            check=True,
        )

    print("PASS converter: TQ1_0, TQ2_0, STQ1_0, legacy Pair-v6, exact/inexact I2_S scale handling, I2_V4, partial tile, metadata copy, and verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
