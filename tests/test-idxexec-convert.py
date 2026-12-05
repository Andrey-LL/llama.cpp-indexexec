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
        np.linspace(-1.0, 1.0, 2 * 33 * 256, dtype=np.float32).reshape(2, 33, 256),
        Q.TQ2_0,
    )
    writer.add_tensor("blk.0.ffn_up.weight", tq2, raw_dtype=Q.TQ2_0)
    tq1 = quantize(
        np.linspace(-1.0, 1.0, 256, dtype=np.float32).reshape(1, 256),
        Q.TQ1_0,
    )
    writer.add_tensor("blk.0.ffn_down.weight", tq1, raw_dtype=Q.TQ1_0)

    # Selector zero maps to one valid structural state; d=0.5 is FP16 exact.
    stq1 = np.zeros(42, dtype=np.int8)
    stq1.view(np.uint8)[40:42] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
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

        subprocess.run(
            [str(converter), str(source), str(output), "--tq2-code-map", "n0p0"],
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
            "blk.0.ffn_up.weight": (int(Q.IDXEXEC_MASK32), 4 * 2112),  # E=2, N=33 partial tiles.
            "blk.0.ffn_down.weight": (int(Q.IDXEXEC_MASK32), 2112),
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
        experts, outputs, k_size = 2, 33, 256
        tiles = (outputs + 31) // 32
        bytes_per_tile = (k_size // 4) * 32
        q2_code_bytes = experts * tiles * bytes_per_tile
        code_to_trit = (-1, 0, 1, 0)
        for expert in range(experts):
            for output_row in range(outputs):
                source_row = expert * outputs + output_row
                source_block = source_q2[source_row * 66 : (source_row + 1) * 66]
                for k in range(k_size):
                    source_byte = source_block[(k // 128) * 32 + (k % 32)]
                    code = (int(source_byte) >> (((k // 32) % 4) * 2)) & 3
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
                target_scale_offset = q2_code_bytes + (
                    (expert * tiles + output_row // 32) * 32 + output_row % 32
                ) * 2
                assert bytes(mask_q2[target_scale_offset : target_scale_offset + 2]) == bytes(source_block[64:66])

        # Independently decode TQ1_0's wrapped base-3 digit layout for its
        # single-row fixture and compare every Mask32 trit and source scale.
        source_tq1 = np.asarray(source_tensors["blk.0.ffn_down.weight"].data).reshape(-1)
        mask_tq1 = np.asarray(converted["blk.0.ffn_down.weight"].data).reshape(-1)
        powers_of_three = (1, 3, 9, 27, 81)
        for k in range(256):
            if k < 160:
                digit, code = k // 32, int(source_tq1[k % 32])
            elif k < 240:
                within = k - 160
                digit, code = within // 16, int(source_tq1[32 + within % 16])
            else:
                within = k - 240
                digit, code = within // 4, int(source_tq1[48 + within % 4])
            trit = (((code * powers_of_three[digit]) & 0xFF) * 3 >> 8) - 1
            masks = int(mask_tq1[(k // 4) * 32])
            bit = 1 << (k % 4)
            decoded = 1 if masks & bit else (-1 if masks & (bit << 4) else 0)
            assert decoded == trit, (k, decoded, trit)
        assert bytes(mask_tq1[2048:2050]) == bytes(source_tq1[52:54])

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
