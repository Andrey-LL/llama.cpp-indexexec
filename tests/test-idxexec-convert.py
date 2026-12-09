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
    from gguf.quants import INDEXEXEC_NATIVE_TYPES, quant_shape_to_byte_shape, quantize
except ImportError as exc:
    print(f"FAIL converter fixture: Python GGUF dependencies unavailable: {exc}", file=sys.stderr)
    raise SystemExit(1)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(path: Path, *, i2s_scale: float = 0.5, invalid_scale_type: str | None = None) -> None:
    writer = GGUFWriter(path, "llama")
    writer.add_block_count(1)

    # TQ2_0's four code points are supplied explicitly by the model contract
    # when the converter is invoked; this fixture uses only codes 0, 1, and 2.
    tq2 = quantize(
        np.linspace(-1.0, 1.0, 2 * 33 * 512, dtype=np.float32).reshape(2, 33, 512),
        Q.TQ2_0,
    )
    if invalid_scale_type == "TQ2_0":
        tq2.view(np.uint8).reshape(-1)[64:66] = np.frombuffer(struct.pack("<H", 0x7E00), dtype=np.uint8)
    writer.add_tensor("blk.0.ffn_up.weight", tq2, raw_dtype=Q.TQ2_0)
    tq1 = quantize(
        np.linspace(-1.0, 1.0, 512, dtype=np.float32).reshape(1, 512),
        Q.TQ1_0,
    )
    if invalid_scale_type == "TQ1_0":
        tq1.view(np.uint8).reshape(-1)[52:54] = np.frombuffer(struct.pack("<H", 0xFC00), dtype=np.uint8)
    writer.add_tensor("blk.0.ffn_down.weight", tq1, raw_dtype=Q.TQ1_0)

    # Selector zero maps to one valid structural state; d=0.5 is FP16 exact.
    stq1 = np.zeros(42, dtype=np.int8)
    stq_bytes = stq1.view(np.uint8)
    for group in range(64):
        state = group % 32
        stq_bytes[group // 2] |= np.uint8((state & 15) << (4 * (group & 1)))
        stq_bytes[32 + group // 8] |= np.uint8(((state >> 4) & 1) << (group & 7))
    stq_bytes[40:42] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
    if invalid_scale_type == "STQ1_0":
        stq_bytes[40:42] = np.frombuffer(struct.pack("<H", 0x7C00), dtype=np.uint8)
    writer.add_tensor("blk.0.attn_v.weight", stq1, raw_shape=(1, 256), raw_dtype=Q.STQ1_0)

    i2s = np.zeros(256 // 4 + 32, dtype=np.int8)
    i2s[256 // 4 : 256 // 4 + 4] = np.frombuffer(
        np.float32(i2s_scale).tobytes(), dtype=np.int8
    )
    if invalid_scale_type == "I2_S":
        i2s[256 // 4 : 256 // 4 + 4] = np.frombuffer(struct.pack("<I", 0x7FC00001), dtype=np.int8)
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
    if invalid_scale_type == "Pair-v6":
        struct.pack_into("<H", pair_bytes, 32 * (256 // 4), 0xFC00)
    writer.add_tensor(
        "blk.0.attn_k.weight", pair_v6,
        raw_shape=(32, 256), raw_dtype=Q.IDXEXEC_RESERVED_152,
    )
    writer.add_tensor("output_norm.weight", np.ones((8,), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def check_group_formats(converter: Path, root: Path) -> None:
    rng=np.random.default_rng(814)
    for qt,group,block_bytes,target in (
        (Q.Q2_0,64,18,Q.IDXEXEC_MASK32_S64),
        (Q.PQ2_0,128,34,Q.IDXEXEC_MASK32_S128),
        (Q.PTQ1_0,128,28,Q.IDXEXEC_MASK32_S128),
    ):
        E,N,K=2,33,3*group
        original=np.empty((E,N,3,block_bytes),dtype=np.uint8)
        trits=np.empty((E,N,K),dtype=np.int8)
        scales=np.empty((E,N,3),dtype=np.uint16)
        for e in range(E):
            for n in range(N):
                for b in range(3):
                    block=original[e,n,b]; sb=(0x0001,0x3c00,0x4200,0x8001,0x3800)[(e+n+b)%5];scales[e,n,b]=sb
                    if qt==Q.PTQ1_0:
                        block[:26]=rng.integers(0,256,26,dtype=np.uint8)
                        block[26:]=np.frombuffer(struct.pack('<H',sb),dtype=np.uint8)
                        vals=[];pos=0
                        for width,count in ((16,5),(8,5),(2,4)):
                            for digit in range(count):
                                for j in range(width):
                                    vals.append((((int(block[pos+j])*3**digit)&255)*3>>8)-1)
                            pos+=width
                        trits[e,n,b*group:(b+1)*group]=vals
                    else:
                        block[:2]=np.frombuffer(struct.pack('<H',sb),dtype=np.uint8)
                        vals=rng.integers(0,3,group,dtype=np.uint8)
                        trits[e,n,b*group:(b+1)*group]=vals.astype(np.int8)-1
                        block[2:]=vals[::4]|(vals[1::4]<<2)|(vals[2::4]<<4)|(vals[3::4]<<6)
        def write(path,data):
            writer=GGUFWriter(path,'llama');writer.add_block_count(1)
            writer.add_tensor('blk.0.ffn_up.weight',data.reshape(-1).view(np.int8),raw_shape=(E,N,K),raw_dtype=qt)
            writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_tensors_to_file();writer.close()
        source=root/(qt.name+'-source.gguf');out=root/(qt.name+'-target.gguf')
        write(source,original);source_hash=sha256(source)
        subprocess.run([str(converter),'--strict-native',str(source),str(out)],check=True)
        subprocess.run([str(converter),'--strict-native','--verify',str(source),str(out)],check=True)
        assert sha256(source)==source_hash
        t=GGUFReader(out).tensors[0];assert t.tensor_type==target
        data=np.asarray(t.data).reshape(-1).view(np.uint8)
        tiles=(N+31)//32;code_bytes=E*tiles*K*8
        assert data.size==code_bytes+E*tiles*3*64
        for e in range(E):
            for n in range(N):
                ti=e*tiles+n//32
                for k in range(K):
                    c=int(data[(ti*(K//4)+k//4)*32+n%32]);j=k%4
                    assert ((c>>j)&1)-((c>>(j+4))&1)==int(trits[e,n,k])
                for b in range(3):
                    off=code_bytes+(ti*3+b)*64+(n%32)*2
                    assert struct.unpack_from('<H',data,off)[0]==scales[e,n,b]
        if qt!=Q.PTQ1_0:
            bad=original.copy();bad[0,0,0,0:2]=np.frombuffer(struct.pack('<H',0x3c00),dtype=np.uint8);bad[0,0,0,2]|=3
            src=root/(qt.name+'-nonternary.gguf');dst=root/(qt.name+'-rejected.gguf');write(src,bad)
            ret=subprocess.run([str(converter),'--strict-native',str(src),str(dst)])
            assert ret.returncode!=0 and not dst.exists()
        invalid=original.copy()
        scale_offset = 26 if qt == Q.PTQ1_0 else 0
        invalid[0,0,0,scale_offset:scale_offset+2]=np.frombuffer(struct.pack('<H',0x7e00),dtype=np.uint8)
        invalid_src=root/(qt.name+'-nonfinite-scale.gguf');invalid_dst=root/(qt.name+'-rejected-scale.gguf')
        write(invalid_src,invalid)
        ret=subprocess.run([str(converter),'--strict-native',str(invalid_src),str(invalid_dst)])
        assert ret.returncode!=0 and not invalid_dst.exists(),(qt.name,'nonfinite scale accepted')
        print('PASS exact scale groups',qt.name)


def check_python_cpp_python_native_roundtrip(cpp_roundtrip: Path, root: Path) -> None:
    logical_shape = (2, 33, 256)
    source = root / "python-native-types.gguf"
    output = root / "python-native-types-cpp-roundtrip.gguf"
    writer = GGUFWriter(source, "llama")
    writer.add_block_count(1)
    expected: dict[str, tuple[Q, bytes]] = {}
    for tensor_type in INDEXEXEC_NATIVE_TYPES:
        byte_count = quant_shape_to_byte_shape(logical_shape, tensor_type)[0]
        for storage_dtype in (np.uint8, np.int8):
            name = f"native.{tensor_type.name}.{np.dtype(storage_dtype).name}"
            if storage_dtype is np.uint8:
                payload = np.arange(byte_count, dtype=np.uint8)
            else:
                payload = (np.arange(byte_count, dtype=np.int16) - 128).astype(np.int8)
            writer.add_tensor(name, payload, raw_shape=logical_shape, raw_dtype=tensor_type)
            expected[name] = (tensor_type, payload.tobytes())
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    subprocess.run([str(cpp_roundtrip), "copy", str(source), str(output)], check=True)
    tensors = {tensor.name: tensor for tensor in GGUFReader(output).tensors}
    assert tensors.keys() == expected.keys()
    for name, (tensor_type, payload) in expected.items():
        tensor = tensors[name]
        assert tensor.tensor_type == tensor_type
        assert tuple(tensor.shape.tolist()) == (256, 33, 2)
        assert tensor.data.nbytes == len(payload)
        assert tensor.data.tobytes() == payload, name
    print("PASS Python -> C++ -> Python round-trip for all seven native types, uint8/int8 payloads")

    cpp_output = root / "cpp-native-types.gguf"
    subprocess.run([str(cpp_roundtrip), "generate", str(cpp_output)], check=True)
    tensors = {tensor.name: tensor for tensor in GGUFReader(cpp_output).tensors}
    assert tensors.keys() == expected.keys()
    cpp_expected = expected.copy()
    changed_name = "native.IDXEXEC_MASK32.uint8"
    changed_size = quant_shape_to_byte_shape(logical_shape, Q.IDXEXEC_MASK32_S128)[0]
    cpp_expected[changed_name] = (
        Q.IDXEXEC_MASK32_S128,
        np.arange(changed_size, dtype=np.uint8).tobytes(),
    )
    for name, (tensor_type, python_payload) in cpp_expected.items():
        tensor = tensors[name]
        assert tensor.tensor_type == tensor_type
        assert tuple(tensor.shape.tolist()) == (256, 33, 2)
        assert tensor.data.tobytes() == python_payload, name
    print("PASS C++ -> Python round-trip for all seven native types, uint8/int8 payloads")



def main() -> int:
    if len(sys.argv) != 3:
        print("usage: test-idxexec-convert.py CONVERTER CPP_ROUNDTRIP_HELPER", file=sys.stderr)
        return 2
    converter = Path(sys.argv[1]).resolve()
    cpp_roundtrip = Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory(prefix="idxexec-convert-test-") as temp:
        root = Path(temp)
        check_python_cpp_python_native_roundtrip(cpp_roundtrip, root)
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

        protected = root / "protected.gguf"
        protected.write_bytes(b"keep-existing-output")
        refused = subprocess.run([str(converter), "--strict-native", str(source), str(protected),
                                  "--tq2-code-map", "n0p0"])
        assert refused.returncode != 0 and protected.read_bytes() == b"keep-existing-output"

        for bad_type in ("TQ1_0", "TQ2_0", "STQ1_0", "I2_S", "Pair-v6"):
            bad_source = root / f"nonfinite-{bad_type}.gguf"
            bad_output = root / f"rejected-{bad_type}.gguf"
            write_fixture(bad_source, invalid_scale_type=bad_type)
            rejected = subprocess.run([str(converter), "--strict-native", str(bad_source),
                                       str(bad_output), "--tq2-code-map", "n0p0"])
            assert rejected.returncode != 0 and not bad_output.exists(), bad_type

        race_output = root / "race.gguf"
        race_command = [str(converter), "--strict-native", str(source), str(race_output),
                        "--tq2-code-map", "n0p0"]
        first = subprocess.Popen(race_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        second = subprocess.Popen(race_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        first_stdout, first_stderr = first.communicate()
        second_stdout, second_stderr = second.communicate()
        assert sum(code == 0 for code in (first.returncode, second.returncode)) == 1, (
            first.returncode, first_stdout, first_stderr,
            second.returncode, second_stdout, second_stderr)
        GGUFReader(race_output)
        race_verify = subprocess.run([str(converter), "--verify", "--strict-native",
                                     str(source), str(race_output), "--tq2-code-map", "n0p0"])
        assert race_verify.returncode == 0
        assert not list(root.glob(".race.gguf.idxexec-tmp-*"))

        source_tensors = {tensor.name: tensor for tensor in GGUFReader(source).tensors}
        converted = {tensor.name: tensor for tensor in GGUFReader(output).tensors}
        expected = {
            "blk.0.ffn_up.weight": (int(Q.IDXEXEC_MASK32), 4 * 4224),  # E=2, N=33 partial tiles.
            "blk.0.ffn_down.weight": (int(Q.IDXEXEC_MASK32), 4224),
            "blk.0.ffn_gate.weight": (int(Q.IDXEXEC_MASK32_F32T), 2052),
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
        assert bytes(np.asarray(converted["blk.0.ffn_gate.weight"].data).reshape(-1)[2048:2052]) == bytes.fromhex("0000003f")
        assert int(np.asarray(converted["blk.0.attn_q.weight"].data).reshape(-1)[0]) == 0xF0
        assert bytes(np.asarray(converted["blk.0.attn_q.weight"].data).reshape(-1)[2048:2050]) == bytes.fromhex("003c")

        inexact_source = root / "inexact-i2s.gguf"
        exact_output = root / "tensor-f32-scale.gguf"
        write_fixture(inexact_source, i2s_scale=0.1)
        source_hash = sha256(inexact_source)
        subprocess.run([str(converter), "--strict-native", str(inexact_source), str(exact_output),
                        "--tq2-code-map", "n0p0"], check=True)
        converted = {tensor.name: tensor for tensor in GGUFReader(exact_output).tensors}
        t=converted["blk.0.ffn_gate.weight"]
        assert int(t.tensor_type)==int(Q.IDXEXEC_MASK32_F32T)
        assert t.n_bytes==2052
        assert bytes(np.asarray(t.data).reshape(-1)[2048:2052])==bytes.fromhex("cdcccc3d")
        subprocess.run([str(converter), "--verify", "--strict-native", str(inexact_source), str(exact_output),
                        "--tq2-code-map", "n0p0"], check=True)
        assert sha256(inexact_source)==source_hash
        check_group_formats(converter,root)

    print("PASS converter: source decoding, finite-scale rejection, atomic no-clobber publication, concurrent conversion, and exact verification")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
