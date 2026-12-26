# Security policy

## Reporting a vulnerability

Report security issues privately through GitHub's private vulnerability reporting on this repository
(Security tab, "Report a vulnerability"). Do not open a public issue for a security problem.

hypr-cpp is maintained by one person on a best-effort basis. Expect a first reply within 14 days.

## Scope

hypr-cpp is a fork of llama.cpp. Issues in code that hypr-cpp did not change should also go upstream to
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/security). hypr-specific code includes the TurboQuant KV
types, the PTQ1_0 prefill kernels, MTP drafting changes, the gated delta net kernels and the loop-model work.

## Using hypr-cpp safely

The same advice as upstream applies:

- Treat model files from unknown sources as untrusted input. Only load GGUF files you trust.
- `llama-server` has no authentication by default. Bind it to `127.0.0.1` or put it behind an authenticating proxy.
- Do not expose the server to untrusted networks or users without sandboxing.
