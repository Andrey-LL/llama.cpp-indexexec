# Contributing

This repository integrates IndexExec with the llama.cpp runtime. IndexExec owns the native ternary matrix kernels; this repository owns GGUF conversion and runtime graph/backend integration.

Keep changes focused and preserve upstream and vendor copyright and license notices. For converter changes, document the affected source and output formats and the exact scale/code mapping. For runtime changes, state the affected graph operations and tensor shapes. Throughput measurements alone do not establish output parity.

Use GitHub Issues for bugs and focused pull requests for changes. Include the commands and results for checks you run. No project-owned automated CI is currently configured, so the absence of a workflow result is not a passing check.
