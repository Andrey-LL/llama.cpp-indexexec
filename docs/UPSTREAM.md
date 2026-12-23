# Upstream provenance

`llama.cpp-indexexec` is derived from the llama.cpp source family, including the PrismML fork, and integrates the separately maintained IndexExec GGML package.

## Source history

The imported source history does not identify a verified upstream base commit. The project does not claim an exact fork point. Copyright headers, `AUTHORS`, and component license files remain in the tree. The original root GGML MIT license from the audited source snapshot is preserved at `licenses/LICENSE-GGML-MIT.txt`; project-specific IndexExec integration contributions are covered by the root Apache-2.0 license. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Paired release source

The v0.1.2 release source pair is IndexExec `2e55997534a6c53794b360190de89ea4bf52f50a` and Runtime `fbb7ca128795f0534d040675ce9c8b1ec2af0b96`, tagged `v0.1.2` on the `main` branch in each repository. Use these revisions together. Their GGML trees contain the same IndexExec implementation; the small remaining file differences are documented release integration changes. This records the tested release pair, not a claim that arbitrary library and Runtime revisions are compatible.

The bundled `ggml/` source is the corresponding IndexExec implementation. The runtime package check rejects a stock GGML package. These hashes do not imply compatibility with arbitrary GGML or llama.cpp revisions.

## Measurements

The published model throughput measurements were produced with IndexExec `4fe72739747cd2d8d502d710cb234c5cd44446b5` and Runtime `96ee6a1c4ab78da6f902ae7cc9af6d573c1b1e1f`. These are the original measurement revisions, not the v0.1.2 release pair, and they were not rerun for v0.1.2. Do not attribute them to a fresh build of the release pair. See the IndexExec benchmark report for commands, source hashes and limits.

## Automation

This source snapshot intentionally contains no GitHub Actions workflows. Inherited build, self-hosted, AI-review, package-publishing, Docker, and PrismML release workflows were removed. Runtime backends, CMake presets, and build configurations remain in the source tree. No automated test result is implied by the absence of workflows.
