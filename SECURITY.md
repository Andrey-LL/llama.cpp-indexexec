# Security policy

This is a derivative runtime that includes llama.cpp, PrismML, GGML, and third-party components.

For a vulnerability in the IndexExec-specific runtime integration, use [GitHub private vulnerability reporting](https://github.com/Andrey-LL/llama.cpp-indexexec/security/advisories/new) if it is enabled for this repository. If private reporting is unavailable, open an issue asking for a private contact channel; do not include exploit details, credentials, or sensitive model data in a public issue.

For a vulnerability confined to inherited upstream or vendor code, use that component's own security policy. No response-time commitment is made by this repository.

Treat untrusted GGUF files and inputs as untrusted data and run them in an isolated environment appropriate to your threat model.
