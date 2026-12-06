# Upstream provenance — release preparation record

Known lineage: https://github.com/ggml-org/llama.cpp and https://github.com/PrismML-Eng/llama.cpp.

The audited runtime snapshot is `03ef21f296e5985ee3f0dcc3a68b1164ee77e53c`. Its inherited README identifies the PrismML fork (prism/prism-v7). This is not proof of an exact upstream revision. The current repository has a single root commit. Recover the exact base SHA from the development checkout; record the source and retained notices. Preserve the inherited README as `docs/UPSTREAM-README.md` if useful. If exact ancestry cannot be reconstructed, disclose the snapshot origin without inventing a common ancestor.

Matching library snapshot before final patches: `67f476966c527f4e68baab3639d038c6a78d2b0d`. Replace this record with the tested final library commit/release tag before publication. Keep the library and runtime versions paired. Do not claim compatibility with arbitrary versions of the installed `ggml` package.
