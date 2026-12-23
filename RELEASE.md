# Paddock 0.1.26

Muse Glimmer 1.5 with video, Bonsai 2.5, and Inkling 2 Mini from a GGUF. Meta's Muse Glimmer 1.5 watches video and reads pictures, Prism ML's Bonsai 2.5 is a 6 GB ternary 27B for agents, and Inkling 2 Mini now also runs from unsloth's GGUF.

Builds for Windows x64, Linux x64 and the DGX Spark, on NVIDIA GPUs with driver 580 or newer. The macOS pre-release is built from the same commit.

## New

- **Muse Glimmer 1.5 30B** from Meta, served from Meta's official NVFP4 release with its own picture tower and DFlash-2 draft model. It watches video: MP4 and QuickTime files (H.264 and H.265) sent as `video_url` or a data URL, the way Meta's own client sends them, decode on the GPU's video engine, and frames stream into the model while the file is still decoding. It also reads pictures, calls tools and takes a thinking effort per request, with a 256K window by default and 1M native. The draft model makes a single code reply about three times faster, and on the DGX Spark eight short replies at once run at about 366 tokens/s in total. A five-minute video takes about 2 minutes to read the first time on the Spark; questions about it after that answer in under a second.
- **Bonsai 2.5 27B** from Prism ML, in ternary weights and tuned for agents: a 6 GB GGUF with an optional 0.9 GB picture tower, at Bonsai 2's speed.
- **Inkling 2 Mini from unsloth's GGUF** (UD-Q4_K_XL), the same release's weights in a 4-bit GGUF, with its picture tower. On the DGX Spark a single reply runs at about 50 tokens/s, and a 6400-word prompt gets its first token in about 2.6 s.
- Video in the Studio: attach an MP4 or QuickTime file to a model that watches video, with a poster and a player in the message. Models say so in `/v1/models`.

## Improved

- Pictures on Gemma 4 and Muse Glimmer: picture prompts asked together share one pass, and a picture asked behind a long video no longer waits for the whole video: asked 20 s after a five-minute video, its first token came after 11.8 s instead of 138.6 s.
- Gemma 4-family models read a long prompt in bigger steps when nothing else is running, so it starts sooner.

## Fixed

- When Muse Glimmer 1.5 wrote a line of text and then called a tool, the call's markup could stream as text before the call, on chat completions, Responses and Messages. It's withheld until the call is complete.

## Known issues

- Muse Glimmer 1.5, Bonsai 2.5, Kolibri 1.1, Faces, Ripple 65B Preview, Inkling 2 Mini, Flint, Unlimited-OCR 2, Nemotron 3.5 Transcribe, Super VL, Parse, Embed, Rerank and ASR Streaming, and Gemma 4 12B, run on NVIDIA GPUs only for now. Qwen 4's official FP8 build and Flint need Ada or newer. Muse Glimmer 1.5, Ripple, Inkling, Transcribe and Super VL need an RTX 50-series or RTX PRO Blackwell card or the DGX Spark, and don't run on the B200 yet.
- Qwen 4 reads its 22 GB n-gram embedding from the file on every token, so keep its weights on fast local storage, not a network mount. Video input isn't served yet.
- On the Mac, Qwen 4 has no draft layer and no video input, and its text matches the reference on 7 of 8 test prompts so far.
- Each Faces recognizer makes its own kind of embedding, so a gallery enrolled under one recognizer has to be enrolled again after switching to another; until then it answers `collection_model_mismatch`.
- Inkling 2 Mini still reasons at its lowest thinking effort, and in long reasoning it can get stuck re-checking its own work, so set output and turn limits. Prompts with pictures don't use its prompt cache yet.
- Ripple 65B Preview is text only.
- Muse Glimmer 1.5 always reasons first, even at low effort. A long video takes minutes to read the first time; questions about it after that answer in under a second. Fragmented MP4 files aren't read yet.
- Bonsai 2.5 doesn't speculate yet (its MTP head isn't served), and long prompts read slower than on models of its size that aren't ternary.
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
