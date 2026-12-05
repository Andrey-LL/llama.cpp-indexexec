import struct
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader


def _write_gguf(path, n_dims_field, dims):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', 0)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def _write_tiled_gguf(path, dims, tensor_type, payload_bytes):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)
    name = b'tiled.weight'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', len(dims))
    for dim in dims:
        buf += struct.pack('<Q', dim)
    buf += struct.pack('<I', tensor_type)
    buf += struct.pack('<Q', 0)
    buf += b'\x00' * 64
    buf += b'\x00' * payload_bytes
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


@pytest.mark.parametrize('tensor_type', [153, 154])
def test_idxexec_tiled_tensor_partial_output_tile_size(tmp_path, tensor_type):
    # GGML dimensions are K, N, experts. N=33 requires two physical output
    # tiles per expert, including the padded lane in the last tile.
    p = tmp_path / f'idxexec_{tensor_type}.gguf'
    expected_bytes = 2 * 2 * 1 * 2112
    _write_tiled_gguf(p, [256, 33, 2], tensor_type, expected_bytes)
    tensor = GGUFReader(p).tensors[0]
    assert tensor.tensor_type.value == tensor_type
    assert tensor.n_bytes == expected_bytes
    assert tensor.data.shape == (expected_bytes,)


@pytest.mark.parametrize('tensor_type', [153, 154])
def test_idxexec_tiled_tensor_rejects_non_block_aligned_k(tmp_path, tensor_type):
    p = tmp_path / f'idxexec_bad_k_{tensor_type}.gguf'
    _write_tiled_gguf(p, [255, 33], tensor_type, 2112)
    with pytest.raises(ValueError, match='multiple of 256'):
        GGUFReader(p)
