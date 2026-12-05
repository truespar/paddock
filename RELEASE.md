# Paddock 0.1.23

Qwen 4, Kolibri 1.1 and faces. Alibaba's first Qwen 4 model reads pictures and thinks as long as you ask, Aleph Alpha's Kolibri 1.1 arrives from its own GGUF, and a new Faces lane finds and recognises faces in pictures, cameras and RTSP streams, and reads passports and ID cards.

Builds for Windows x64, Linux x64 and the DGX Spark, on NVIDIA GPUs with driver 580 or newer. The macOS pre-release is built from the same commit.

## New

- **Qwen 4 35B-A3B** from Alibaba, a sparse mixture of experts that runs under 4B of itself per token. It reads pictures and screenshots, takes a thinking effort per request (off, low, high or xhigh), calls several tools at once and drafts with its own built-in MTP layer, with a 262K window by default and 1M native. It comes as unsloth's Q8_0 GGUF on any supported NVIDIA card, or Qwen's official FP8 checkpoint on Ada or newer. Its KV cache can also be stored in NVFP4 (`kv_cache_dtype = "nvfp4"`), which holds about 30% more tokens in a quarter less memory than FP8. A picture conversation reuses the prompt cache like a text one: the same picture with a new question gets its first token in 0.15 s instead of 0.92 s.
- **Kolibri 1.1** from Aleph Alpha, 75B with 3.4B active, German and English, from Aleph Alpha's own GGUFs: Q4_K_M by default and Q8_0 for full quality. Its sparse attention, where each query reads its first and last keys plus the 2048 best of the rest, runs natively. On the DGX Spark the Q8_0 decodes at about 56 tokens/s.
- **Faces**: detection, recognition and add-ons behind InsightFace Server's `/v1` API, so its SDK and clients point at Paddock unchanged. Galleries of people with search on the GPU, a camera over a WebSocket, and up to four RTSP camera monitors decoded on the GPU's own video decoder, with faces tracked frame to frame. Add-ons for liveness, quality, age group and gender, glasses and masks, head pose and gaze, landmarks, face mesh and face parsing load only when you turn them on. Eight recognizers to choose from, AdaFace IR-101 by default. It's UniFace's commercially usable model set, run on our own kernels.
- **Passport and ID card reading**: the Faces lane reads the machine-readable zone of a passport or ID card from a picture or the camera (`POST /v1/mrz`, or `mrz=true` on the camera socket), and checks every check digit. Nothing of the zone is logged or stored.
- A Faces page in the Studio: people and their pictures, the camera with live matches against a gallery, the add-ons, and a Document tab that reads a passport's or ID card's zone and takes the picture the moment every check digit holds.

## Improved

- Q8_0 mixture-of-experts models such as Qwen 3.6 35B-A3B read long prompts faster: at 4K tokens the expert layers take about 30-45% less time, with bit-identical output.
- Every vendor in the catalog now has its logo in the Studio and the Mac app.

## Fixed

- Ripple 65B Preview could keep thinking without ever answering at greedy settings. The reasoning loop guard now catches it.

## Known issues

- Qwen 4, Kolibri 1.1, Faces, Ripple 65B Preview, Inkling 2 Mini, Flint, Unlimited-OCR 2, Nemotron 3.5 Transcribe, Super VL, Parse, Embed, Rerank and ASR Streaming, and Gemma 4 12B, run on NVIDIA GPUs only for now. Qwen 4's official FP8 build and Flint need Ada or newer. Ripple, Inkling, Transcribe and Super VL need an RTX 50-series or RTX PRO Blackwell card or the DGX Spark, and don't run on the B200 yet.
- Qwen 4 reads its 22 GB n-gram embedding from the file on every token, so keep its weights on fast local storage, not a network mount. Video input isn't served yet.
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
