# Upstream provenance

`llama.cpp-indexexec` is derived from the llama.cpp source family, including the PrismML fork, and integrates the separately maintained IndexExec GGML package.

## Source history

The imported source history does not identify a verified upstream base commit. The project does not claim an exact fork point. Copyright headers, `AUTHORS`, and component license files remain in the tree. The original root GGML MIT license from the audited source snapshot is preserved at `licenses/LICENSE-GGML-MIT.txt`; project-specific IndexExec integration contributions are covered by the root Apache-2.0 license. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Paired release source

The paired release source snapshot is IndexExec `9e2c3ec109fc388be758bfda2e6ecb89588fb4d0` with Runtime `6ffc12e9ab340bd2f911d509d11eb5dc1f8b92b7`, on the `private-seed/1.0` branch in each repository. Use these revisions together. Their GGML trees contain the same IndexExec implementation; three files differ only in comments or build declarations. This records the source pair, not a claim that arbitrary library and Runtime revisions are compatible.

The bundled `ggml/` source is the corresponding IndexExec implementation. The runtime package check rejects a stock GGML package. These hashes do not imply compatibility with arbitrary GGML or llama.cpp revisions.

## Measurements

The current model throughput table was produced with IndexExec `4fe72739747cd2d8d502d710cb234c5cd44446b5` and Runtime `96ee6a1c4ab78da6f902ae7cc9af6d573c1b1e1f`. The current release commits add repository cleanup and license/install metadata; they do not update those benchmark binaries. See the IndexExec benchmark report for commands, source hashes and limits.

## Automation

This source snapshot intentionally contains no GitHub Actions workflows. Inherited build, self-hosted, AI-review, package-publishing, Docker, and PrismML release workflows were removed. Runtime backends, CMake presets, and build configurations remain in the source tree. No automated test result is implied by the absence of workflows.
