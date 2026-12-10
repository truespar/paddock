# Paddock 0.1.24

A faster Qwen 4. Many concurrent Qwen 4 replies now run up to about 60% faster each on the DGX Spark, a burst of prompts streams its first tokens as each one is ready, and a few NVFP4 checkpoints now run their activations the way they were calibrated.

Builds for Windows x64, Linux x64 and the DGX Spark, on NVIDIA GPUs with driver 580 or newer. The macOS pre-release is built from the same commit.

## Improved

- Qwen 4 is much faster with many replies at once. It now speculates with its own draft layer at every width, its 8-bit layers decode on the tensor cores, and its recurrent state crosses memory once per round instead of twice. On the DGX Spark with 32 replies at once each runs at about 11.5 tokens/s instead of 7, and with 16 at about 16.7 instead of 10. Fixed-length requests (`ignore_eos`) now speculate too.
- A burst of Qwen 4 prompts streams each first token as soon as its prompt is read, instead of all of them at the end, and short prompts start a little sooner.
- Concurrent Qwen 4 picture prompts no longer wait for each other's pictures: a picture goes through the image reader when its own prompt is about to be read, and a prompt resumed from the prompt cache skips it.
- Qwen 4's official FP8 checkpoint reads pictures with its own built-in tower, so it needs no separate picture download.

## Fixed

- Nemotron 3.5 Lightning's NVFP4 build quantized its prompt activations to 4 bits, though the checkpoint declares them 16-bit. They now stay 16-bit, as NVIDIA calibrated them. On the DGX Spark a 28K-word prompt gets its first token in about 5.4 s, against 4.8 s with the old shortcut.
- The NVFP4 builds of Qwen 3.8 Flash-Next quantized their 4-bit activations with block scales alone and ignored the input scales the checkpoint calibrates. They now use them.
- Some Qwen 4 prompts ran 5-27% slow at random, when the model's load had pushed its n-gram table out of the file cache. The table is now kept warm after loading.

## macOS (pre-release)

- Qwen 4 35B-A3B runs natively on Metal from its MLX 4-bit build, text only for now.

## Known issues

- Qwen 4, Kolibri 1.1, Faces, Ripple 65B Preview, Inkling 2 Mini, Flint, Unlimited-OCR 2, Nemotron 3.5 Transcribe, Super VL, Parse, Embed, Rerank and ASR Streaming, and Gemma 4 12B, run on NVIDIA GPUs only for now. Qwen 4's official FP8 build and Flint need Ada or newer. Ripple, Inkling, Transcribe and Super VL need an RTX 50-series or RTX PRO Blackwell card or the DGX Spark, and don't run on the B200 yet.
- Qwen 4 reads its 22 GB n-gram embedding from the file on every token, so keep its weights on fast local storage, not a network mount. Video input isn't served yet.
- On the Mac, Qwen 4 is text only, and matches the reference on 7 of 8 test prompts so far.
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
