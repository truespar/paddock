# Paddock 0.1.25

Qwen 4 on the Mac, and steadier Qwen 4 everywhere. The Mac app can now download and run Qwen 4 with pictures, and on NVIDIA GPUs a Qwen 4 prompt reads the same alone or batched, reads very long prompts faster, and keeps a smaller recurrent state.

Builds for Windows x64, Linux x64 and the DGX Spark, on NVIDIA GPUs with driver 580 or newer. The macOS pre-release is built from the same commit.

## New

- Qwen 4 35B-A3B in the Mac catalog, from mlx-community's 4-bit MLX build, with its own picture tower. It runs natively on Metal, reads pictures, reuses the prompt cache for picture conversations, and serves four 32K conversations by default.

## Improved

- Qwen 4 keeps its recurrent state in 16-bit. Its checkpoints are half the size, and on the DGX Spark 32 replies at once run at about 12.7 tokens/s each instead of 11.7, with perplexity unchanged.
- Qwen 4 reads very long prompts faster. On the DGX Spark a cold 756K-token prompt now takes about 208 s instead of 298 s, with identical output.

## Fixed

- A Qwen 4 or Qwen 3.8 Flash-Next prompt could read slightly differently depending on what else was being read beside it, how it was split into chunks, or whether it resumed from the prompt cache. Every prompt now gives the same result in all of those cases, and its perplexity on long prompts improved a little as a side effect.

## Known issues

- Kolibri 1.1, Faces, Ripple 65B Preview, Inkling 2 Mini, Flint, Unlimited-OCR 2, Nemotron 3.5 Transcribe, Super VL, Parse, Embed, Rerank and ASR Streaming, and Gemma 4 12B, run on NVIDIA GPUs only for now. Qwen 4's official FP8 build and Flint need Ada or newer. Ripple, Inkling, Transcribe and Super VL need an RTX 50-series or RTX PRO Blackwell card or the DGX Spark, and don't run on the B200 yet.
- Qwen 4 reads its 22 GB n-gram embedding from the file on every token, so keep its weights on fast local storage, not a network mount. Video input isn't served yet.
- On the Mac, Qwen 4 has no draft layer and no video input, and its text matches the reference on 7 of 8 test prompts so far.
- Each Faces recognizer makes its own kind of embedding, so a gallery enrolled under one recognizer has to be enrolled again after switching to another; until then it answers `collection_model_mismatch`.
- Inkling 2 Mini still reasons at its lowest thinking effort, and in long reasoning it can get stuck re-checking its own work, so set output and turn limits. Prompts with pictures don't use its prompt cache yet.
- Ripple 65B Preview is text only.
- On the Mac, Whisper still fails clips shorter than about 3 s. The fix in 0.1.21 hasn't reached Metal yet.
- Unlimited-OCR 2 has one trained mode, multi-page parsing. There's no free-text or figure mode.
- On a live socket, Nemotron 3.5 Transcribe times and scores each word but doesn't label speakers, since each utterance would number its own.
- Phonon has one English voice, no voice cloning or speed control, and doesn't spell out numbers or currency.
- PaddleOCR-VL's layout pipeline is NVIDIA-only; on the Mac it reads whole pages.
- On the Mac, LightOnOCR-3 0.8B on MLX reads the same text as the reference, but a few boxes are off by up to about half a percent of the page.
- On the Mac, Nemotron on MLX matches the reference's first token on every test prompt, but not yet the full reply on all of them.
- SAM 3 and TIC Forestry are NVIDIA-only, and their downloads need a Hugging Face account that has accepted the model licence. TIC Forestry is made for Swedish aerial imagery at 0.5 m.
- EmbeddingGemma 2 audio clips are limited to 30 seconds.
- Laya is text-only, and its confidence isn't calibrated for more than ten options. The English checkpoint ships an out-of-range temperature for that case, which we clamp the same way Laya's own server does.
- On the NVFP4 versions of Qwen 3.8 Flash-Next, a greedy speculative reply can differ from plain decoding at a near tie. That's numerics, not a wrong answer.
- On-demand loading only covers Whisper so far.
