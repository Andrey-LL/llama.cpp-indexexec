# Upstream provenance

`llama.cpp-indexexec` is derived from the llama.cpp source family, including the PrismML fork, and integrates the separately maintained IndexExec GGML package.

## Source history

The imported source history does not identify a verified upstream base commit. The project does not claim an exact fork point. Copyright headers, `AUTHORS`, and component license files remain in the tree. The original root GGML MIT license from the audited source snapshot is preserved at `licenses/LICENSE-GGML-MIT.txt`; project-specific IndexExec integration contributions are covered by the root Apache-2.0 license. See `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Paired release source

The paired release is maintained on the `private-seed/1.0` branch in both repositories. The current cleanup commits are based on the audited heads IndexExec `637701df2f7df9b03d117dbfde9267a9d3c98bdf` and Runtime `7d862a0f8c147bdf23415bbd553bc89125a8b5d4`; use the branch heads for the resulting source pair.

The bundled `ggml/` source is the corresponding IndexExec implementation. The runtime package check rejects a stock GGML package, but the pair must still be built and installed from matching source revisions. These hashes do not imply compatibility with arbitrary GGML or llama.cpp revisions.

## Measurements

The current model throughput table was produced with IndexExec `4fe72739747cd2d8d502d710cb234c5cd44446b5` and Runtime `96ee6a1c4ab78da6f902ae7cc9af6d573c1b1e1f`. The current release commits add repository cleanup and license/install metadata; they do not update those benchmark binaries. See the IndexExec benchmark report for commands, source hashes and limits.

## Automation

This source snapshot intentionally contains no GitHub Actions workflows. Inherited build, self-hosted, AI-review, package-publishing, Docker, and PrismML release workflows were removed. Runtime backends, CMake presets, and build configurations remain in the source tree. No automated test result is implied by the absence of workflows.
