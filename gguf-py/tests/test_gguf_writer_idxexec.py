import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType as Q
from gguf.quants import INDEXEXEC_NATIVE_TYPES, quant_shape_to_byte_shape


LOGICAL_SHAPE = (2, 33, 256)  # NumPy order: experts, output rows, K


def _write(path, payload, tensor_type, shape=LOGICAL_SHAPE):
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("native.weight", payload, raw_shape=shape, raw_dtype=tensor_type)
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("tensor_type", INDEXEXEC_NATIVE_TYPES)
@pytest.mark.parametrize("storage_dtype", (np.uint8, np.int8))
def test_native_writer_round_trip_logical_shape_and_physical_payload(tmp_path, tensor_type, storage_dtype):
    physical_size = quant_shape_to_byte_shape(LOGICAL_SHAPE, tensor_type)[0]
    if storage_dtype is np.uint8:
        payload = np.arange(physical_size, dtype=np.uint8)
    else:
        payload = (np.arange(physical_size, dtype=np.int16) - 128).astype(np.int8)

    path = tmp_path / f"{tensor_type.name}-{np.dtype(storage_dtype).name}.gguf"
    _write(path, payload, tensor_type)

    tensor = GGUFReader(path).tensors[0]
    assert tensor.tensor_type == tensor_type
    assert tuple(tensor.shape.tolist()) == tuple(reversed(LOGICAL_SHAPE))
    assert tensor.n_bytes == physical_size
    assert tensor.data.nbytes == physical_size
    assert tensor.data.tobytes() == payload.tobytes()


@pytest.mark.parametrize("tensor_type", INDEXEXEC_NATIVE_TYPES)
def test_native_writer_rejects_bad_payload_length_and_missing_logical_shape(tmp_path, tensor_type):
    expected = quant_shape_to_byte_shape(LOGICAL_SHAPE, tensor_type)[0]
    writer = GGUFWriter(None, "llama")
    with pytest.raises(ValueError, match="requires .* physical bytes"):
        writer.add_tensor_info("bad", LOGICAL_SHAPE, np.uint8, expected - 1, tensor_type)

    payload = np.zeros(expected - 1, dtype=np.uint8)
    with pytest.raises(ValueError, match="requires .* physical bytes"):
        writer.add_tensor("bad", payload, raw_shape=LOGICAL_SHAPE, raw_dtype=tensor_type)

    with pytest.raises(ValueError, match="requires raw_shape"):
        writer.add_tensor("missing-shape", np.zeros(expected, dtype=np.uint8), raw_dtype=tensor_type)

    with pytest.raises(ValueError, match="not a multiple"):
        writer.add_tensor_info("bad-k", (2, 33, 255), np.uint8, expected, tensor_type)


@pytest.mark.parametrize("tensor_type", INDEXEXEC_NATIVE_TYPES)
@pytest.mark.parametrize("storage_dtype", (np.uint8, np.int8))
def test_native_add_tensor_info_keeps_logical_shape(tensor_type, storage_dtype):
    expected = quant_shape_to_byte_shape(LOGICAL_SHAPE, tensor_type)[0]
    writer = GGUFWriter(None, "llama")
    writer.add_tensor_info("native.weight", LOGICAL_SHAPE, storage_dtype, expected, tensor_type)
    info = writer.tensors[0]["native.weight"]
    assert tuple(info.shape) == LOGICAL_SHAPE
    assert info.dtype == tensor_type
    assert info.nbytes == expected


@pytest.mark.parametrize("tensor_type", INDEXEXEC_NATIVE_TYPES)
def test_native_empty_tensor_has_no_physical_footer(tensor_type):
    assert quant_shape_to_byte_shape((2, 0, 256), tensor_type) == (0,)
