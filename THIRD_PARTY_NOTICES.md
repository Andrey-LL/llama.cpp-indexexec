# Third-party notices

## Inherited GGML source

The original root license file at the audited source snapshot was the MIT license identifying The ggml authors. Its text is preserved verbatim in [`licenses/LICENSE-GGML-MIT.txt`](licenses/LICENSE-GGML-MIT.txt). The exact imported upstream base commit is not established; see [`docs/UPSTREAM.md`](docs/UPSTREAM.md).

## Component license files retained in this tree

- `gguf-py/LICENSE` (MIT)
- `licenses/LICENSE-jsonhpp` (MIT)
- `vendor/cpp-httplib/LICENSE`
- `vendor/hash/rotate-bits/LICENSE.md`
- `vendor/hash/sha256/LICENSE`
- `vendor/hash/xxhash/LICENSE`
- `tools/ui/src/lib/vendors/big-integer/LICENSE` (public domain dedication)
- `tools/ui/src/lib/vendors/nerdamer-prime/LICENSE` (MIT)

This list names the standalone component license files; it does not replace file-level copyright and SPDX notices. For example, selected headers under `ggml/src/ggml-openvino/openvino/` carry Apache-2.0 notices, and selected `ggml/src/ggml-sycl/` files carry both MIT and Apache-2.0 with LLVM exception notices. Keep license alternatives in vendored source headers. The root Apache-2.0 license covers original IndexExec-specific integration contributions and documentation only; inherited and vendor components retain their own terms.
