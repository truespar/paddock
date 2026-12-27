# Paddock 0.1.27

Mistral 5 Nano, Cohere Transcribe 2, and eleven fixes from the community. Mistral's 95B preview runs at the speed of a 7B on Blackwell GPUs, Cohere's Transcribe 2 transcribes 14 languages with word timestamps, and Carl Öst Wilkens fixed eleven real problems in the scheduler, the prefix cache and loading.

Builds for Windows x64, Linux x64 and the DGX Spark, on NVIDIA GPUs with driver 580 or newer. The macOS pre-release is built from the same commit.

## New

- **Mistral 5 Nano** from Mistral, a preview with 95B parameters of which 7B run a token: gated linear attention with a few sparse-attention layers, and 512 experts of which 10 run. It reads pictures, calls tools, takes a thinking effort, and drafts with its own MTP head, with a 256K window by default and 1M native. It comes as unsloth's GGUF by default or as Mistral's own release. On the DGX Spark the GGUF gets a 2K-token prompt's first token in about 0.6 s and runs at about 49 tokens/s for one reply and 175 in total for eight. It needs about 65 GB.
- **Cohere Transcribe 2** (2B) and **Transcribe 2 Nano** (450M) from Cohere: recordings up to 4 hours in 14 languages, verbatim or clean, with 10 ms word timestamps from the model's own heads, automatic language detection, and forced alignment of a transcript you already have. On cards with FP8 (Ada and newer) the encoder runs in the checkpoint's own FP8 class.

## Fixed

Eleven fixes from Carl Öst Wilkens (#39-#49):

- On the DGX Spark, a copy from the GPU into ordinary memory could write part of its bytes a second time, up to 64 KB below its target, and a busy server could crash in the allocator. Those copies now land in pinned memory.
- An idle slot carried along in a decode step could overwrite the first row of whatever cache page it still pointed at, on most CUDA models (gpt-oss, Qwen 3.5 to 3.8, Gemma 4, Granite, Laguna, Nemotron, the OCR models and Qwen3-ASR).
- A request that gave up its slot, because the KV pool ran short or a live request needed the room, could be lost or cut short.
- After a failed decode step, the next request in a slot could get the previous prompt's answer, or the server could spin.
- gpt-oss didn't take pages back from the prompt cache when its pool ran short, so new requests failed, and a resumed prompt could file another prompt's rows as its own cached window.
- On Qwen 4 and Qwen 3.8 Flash-Next, only the first prompt of a batched prompt pass fed the draft head correctly, a picture conversation's checkpoints taken inside a speculative round were filed where they couldn't be found, and the draft head of RadixArk's NVFP4 Flash-Next export ran on undersized scratch buffers.
- A fixed-length request (`ignore_eos`) could have its speculative run cut where its thinking block closed.
- A split GGUF whose first shard holds only metadata, as the larger public GGUFs are split, crashed at the end of loading.

## Known issues

- Mistral 5 Nano, Cohere Transcribe 2, Muse Glimmer 1.5, Bonsai 2.5, Kolibri 1.1, Faces, Ripple 65B Preview, Inkling 2 Mini, Flint, Unlimited-OCR 2, Nemotron 3.5 Transcribe, Super VL, Parse, Embed, Rerank and ASR Streaming, and Gemma 4 12B, run on NVIDIA GPUs only for now. Qwen 4's official FP8 build and Flint need Ada or newer. Mistral 5 Nano, Muse Glimmer 1.5, Ripple, Inkling, Transcribe and Super VL need an RTX 50-series or RTX PRO Blackwell card or the DGX Spark, and don't run on the B200 yet.
- Qwen 4 reads its 22 GB n-gram embedding from the file on every token, so keep its weights on fast local storage, not a network mount. Video input isn't served yet.
- On the Mac, Qwen 4 has no draft layer and no video input, and its text matches the reference on 7 of 8 test prompts so far.
- Each Faces recognizer makes its own kind of embedding, so a gallery enrolled under one recognizer has to be enrolled again after switching to another; until then it answers `collection_model_mismatch`.
- Inkling 2 Mini still reasons at its lowest thinking effort, and in long reasoning it can get stuck re-checking its own work, so set output and turn limits. Prompts with pictures don't use its prompt cache yet.
- Ripple 65B Preview is text only.
- Mistral 5 Nano is a preview release. Model-as-a-service operators and companies above $1B a year need Mistral's commercial licence.
- Cohere Transcribe 2 detects the language but doesn't name it in the response, transcribes whole recordings rather than a live stream, and takes no prompt or context terms.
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
