# Contributing to hypr-cpp

hypr-cpp is a speed-focused fork of llama.cpp. Contributions are welcome, especially:

- Speed or VRAM results on GPUs other than the RTX 4060 Laptop (Turing, Ampere, Blackwell).
- Bug reports with a reproducible command line.
- Kernel work that follows the rules below.

## Rules for changes

- Every speed change comes with numbers: `llama-bench` before and after on the same machine, same model, same flags.
- Output must stay the same or within a stated bound. Run `test-backend-ops` for every op or type you touch, and give a
  perplexity or KL-divergence check for model-level changes.
- No machine-specific constants. Gate fast paths by GPU feature, not by one card, and keep an env switch to turn each
  path off.
- Code and comments in ASCII only; comments short. Follow the existing style of the file you edit.
- Changes that only touch upstream llama.cpp code without a hypr reason belong upstream at
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

## AI-assisted code

AI-assisted code is allowed. Say so in the pull request, and only submit code you have read, tested and can explain.
You are responsible for every line.

## License

By contributing you agree that your work is released under the MIT license in `LICENSE`.
