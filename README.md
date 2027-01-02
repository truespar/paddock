# Paddock

[![Discord](https://img.shields.io/badge/Discord-join%20the%20server-5865F2?logo=discord&logoColor=white)](https://discord.gg/fMeKkPdrsW)

![Paddock Studio](assets/studio-graph.gif)

## Community

Questions, setups that do not work, benchmark results and ideas: the Paddock
Discord, <https://discord.gg/fMeKkPdrsW>. Bugs and model requests are best as GitHub
issues, where the templates ask for what makes a report actionable.

## What it is

AI inference server written in Rust, for NVIDIA GPUs and for Apple Silicon, with an OpenAI and
Anthropic compatible API and a Studio for exploring and comparing models, with artifact support.

It is a native engine and NOT A WRAPPER - the scheduler, the paged KV cache, the memory
management and the kernels, CUDA and Metal, are all part of this repo.

Two binaries, paddock-runner is what runs models and is really the only thing needed but we made
paddock (manager) as a simpler way to get started running models quickly and we added the built-in Studio
that allows users to quickly work with models and test them against any cloud model through OpenRouter
or other endpoints. Paddock (manager) will bundle the Studio to just make it so simple for users
to download, just two binaries and that's all.

On NVIDIA systems, users only need the NVIDIA driver.

On a Mac there is a native app as well: Paddock for macOS, written in Swift, with the manager
and the Studio in one window and our Metal backend running the models. It lives in `apps/macos`.

## macOS support (pre-release)

macOS support is available in [v0.1.27](https://github.com/truespar/paddock/releases/tag/v0.1.27)
for Apple Silicon running **macOS 26 or later**. The native app is pre-release;
expect visual glitches and incomplete features. The native Swift app is under
active development and is not yet feature-complete.

The `-cli.pkg` includes the built-in web Studio, which is currently more complete
than the native app. It is shared between the NVIDIA Windows/Linux versions
(including Linux arm64) and the Apple Silicon version of Paddock.

| Download | What it provides |
|---|---|
| **`.dmg` — native desktop app** | Includes the Swift app, model management, chat and Metal backend. Drag Paddock into Applications. |
| **`-cli.pkg` — command-line installer** | Installs `paddock` and `paddock-runner` into `/usr/local/bin`. Run `paddock` for the manager and browser-based Studio. Does not install the native app. |
| **`-cli.tar.gz` — manual installation** | The same command-line tools in an archive, without an installer. |

You do **not** need the PKG to use the native app. Both options use Paddock's
Metal backend. Downloads are Developer ID signed; the DMG and PKG are notarized.

## Our aim is being the fastest most modern inference platform

Paddock aims at being the fastest inference engine for models that fit on a single
GPU, and for models split over two with tensor parallelism. Two cards work today for
Hy4.1 Flash and Qwen4-35B-A3B (both NVFP4); every other model runs on one.

We currently beat llama.cpp, vLLM, SGLang on tested RTX PRO 6000, B200 with models such as
Qwen 3.8 27B, Qwen 3.6 27B, Gemma 4 31B on FP8/Q8_0 and Q4_K_XL and in most cases on NVFP4.

Paddock is aimed at making it easier for organizations and companies to run open models
in production, mainly on Blackwell GPUs such as the RTX 5090, RTX PRO 6000 and B200. Ampere
is supported and tested as well: the RTX A6000 was the original bring-up card and still runs
the heavy parity suites. Ada Lovelace kernels ship in the pack, but the architecture has no
measured board yet, so the engine serves it with an `UNVALIDATED` warning in the log rather
than a supported claim - the same goes for any other card we have not measured.
Hopper and the A100 have kernels in the source tree but no board and no place in the release
pack. We hope contributors will help close those gaps.

## Supported quants

So far we support native FP8 (block-scaled checkpoints included), NVFP4, MXFP4
and MXFP8, plus the Q8_0 and Q4_K_XL/Q4_K_L/Q4_K_M quantizations, the 3-bit
UD-Q3_K_XL and UD-IQ3_XXS, and Bonsai's ternary PTQ1_0. Qwen 4 can also keep
its KV cache in NVFP4. On Apple Silicon the MLX affine and ternary packages
load as well. Weights load from both GGUF and safetensors.

## Available GPUs for contributors - Free

Contributors can request GPUs from the repo managers and are entitled to between 24 hours and 31 days
of free private usage. Each GPU is private so you are not sharing it with others. You have full access
to the GPU with edit clocks and use NVIDIA Nsight.

We offer freely today:
- NVIDIA RTX 5090
- NVIDIA RTX PRO 6000
- NVIDIA B200

We don't have unlimited capacity, so it is first come, first served, and we encourage you to
use the time rather than idle the machine. We start at 24 hours and gradually extend regular
contributors up to 31 days of "their own GPU".

## Models tested

Every model below runs on the engine today. Sizes are the checkpoint's own, and
`A3B`-style suffixes mean a mixture-of-experts model with that many active parameters.

**Text, vision and tool use**

- **Qwen** - 3.5 9B, 3.6 27B, 3.6 35B-A3B, 3.8 27B, 3.8 Flash Next, and 4
  35B-A3B; Qwen 4 reads pictures, on NVIDIA GPUs (its official FP8 build on
  Ada or newer) and on the Mac from its MLX 4-bit build. NVIDIA's NVFP4 build
  of Qwen 4 is the default on the DGX Spark, and splits over two cards
- **Gemma 4** - 31B, 26B-A4B, and 12B; the 12B also takes speech, on NVIDIA
  GPUs for now
- **DiffusionGemma** - 26B-A4B, which writes a whole block of text per step
- **GPT-OSS** - 20B and 120B
- **Bonsai 2** and **2.5** - 27B, in ternary weights; 2.5 is tuned for agents and
  runs on NVIDIA GPUs for now
- **Granite** - 4.1 8B/30B, 4.2 8B/30B, and 4.1 Vision 4B
- **Laguna 2.1** - XS (33B-A3B) and S (118B-A8B)
- **MiniCPM5** - 2B
- **Muse Glimmer** - 30B, and **1.5** 30B, which also watches video (MP4 decoded
  on the GPU); 1.5 runs on RTX 50-series and RTX PRO Blackwell cards and the
  DGX Spark, not yet on the B200
- **Nemotron 3.5 Lightning** - 30B-A3B
- **Nemotron 3.5 Super VL** - 120B-A12B; reads pictures and documents. About
  75 GB of weights, on a DGX Spark or a 96 GB RTX PRO Blackwell card; not yet
  on the B200
- **Hy4.1 Flash** (Tencent) - 155B with 12B active, reads pictures, and drafts
  for itself. One server takes two 96 GB RTX PRO Blackwell cards (about 52 GB on
  each before the context) and keeps 127 GB of lookup tables in system memory
- **Kolibri 1** and **1.1** (Aleph Alpha) - 78B and 75B, each with about 3.5B
  active, German and English, text only; 1.1 on NVIDIA GPUs for now
- **Flint** (Recursive) - 40B with 2.5B active, for coding agents; text only, on
  NVIDIA GPUs (Ada or newer)
- **Ripple 65B Preview** (Ricursive) - 65B dense, for agentic coding, with its
  own draft model for faster replies; text only. About 65 GB with the draft
  model, on a DGX Spark or a 96 GB RTX PRO Blackwell card; not yet on the B200
- **Inkling 2 Mini** (Thinking Machines) - 26.4B with 5.4B active, for agents,
  tools and coding; reads pictures and screenshots, lets you pick how long it
  thinks, and drafts with its own draft model. On RTX 50-series and RTX PRO
  Blackwell cards and the DGX Spark; not yet on the B200
- **Mistral 5 Nano** (Mistral) - 95B with 7B active, a preview; reads pictures and
  drafts with its own MTP head. About 65 GB, on a DGX Spark or a 96 GB RTX PRO
  Blackwell card; not yet on the B200. Model-as-a-service operators and
  companies above $1B a year need Mistral's commercial licence

**Images**

- **Qwen-Image 2.1** - pictures from a text prompt, and edits of a picture you
  give it (non-commercial licence)

**Decisions**

- **Laya** - answers fixed questions about a text (yes or no, pick one, a
  score) with a calibrated probability each; it powers the Studio's Reads page
- **Clef Flash** 9B and **Clef** 27B (Cloudflare) - decide every question in
  one read of a text, or of up to 16 pictures; on the Reads page too

**Tables**

- **Kumo Tabular** (NVIDIA) - small, medium and large, each for classification
  and regression: give it labelled rows and it predicts the missing column of
  new ones, with no training; it powers the Studio's Tables page

**Faces**

- **Faces** (UniFace's commercially usable set) - finds and recognises faces
  in pictures, a camera or RTSP streams, behind InsightFace Server's `/v1` API,
  with liveness, quality, age and gender, head pose and gaze, landmarks and
  face mesh as add-ons, and reads the machine-readable zone of a passport or
  ID card; it powers the Studio's Faces page. NVIDIA GPUs for now

**Masks and maps**

- **SAM 3** (Meta) - finds every object that a few words or example boxes
  describe, in a picture or a live camera feed, and tracks it frame to frame;
  it powers the Studio's Masks page. NVIDIA GPUs for now, and the download
  needs Meta's licence accepted on Hugging Face
- **TIC Forestry v1** (The Intelligence Company) - land cover and canopy height
  at 1 m from Swedish aerial imagery, near-infrared included. NVIDIA GPUs, and
  the download needs the DINOv3 licence accepted on Hugging Face

**Documents and OCR**

- **LightOnOCR-3** (LightOn) - 0.8B and 4B; reads a page as text, or as
  labelled blocks with their boxes
- **PaddleOCR-VL** 1.6
- **Unlimited-OCR** 3B
- **Unlimited-OCR 2** (Baidu) - 3B; reads a whole multi-page document in one
  request, page by page as labelled blocks with their boxes. NVIDIA GPUs for now
- **Nemotron 3.5 Parse** (NVIDIA) - 0.6B; turns a page into its blocks in
  reading order, each with its box, kind and text. NVIDIA GPUs for now

**Speech**

- **Qwen3-ASR** 1.7B, and **Qwen3 Forced Aligner** 0.6B
- **Cohere Transcribe 2** (Cohere) - 2B and Nano (450M); recordings up to 4
  hours in 14 languages, verbatim or clean, with word timestamps from the
  model's own heads and automatic language detection, and it times a
  transcript you already have. NVIDIA GPUs for now
- **Granite Speech 4.1** - 2B and 2B Plus
- **Nemotron 3 Diarization** (NVIDIA) - who spoke when, overlapping speakers
  included, in recordings up to 4 hours; the Studio draws it as a speaker
  timeline
- **Nemotron 3.5 ASR Streaming** (NVIDIA) - 0.6B; live transcripts that are
  never revised, in 40 languages and locales. NVIDIA GPUs for now
- **Nemotron 3.5 Transcribe** (NVIDIA) - 30B-A4B; recordings up to an hour in
  40 languages, with word timestamps and speaker labels, and it translates
  speech and answers questions about it. On RTX 50-series and RTX PRO Blackwell
  cards and the DGX Spark; not yet on the B200
- **Phonon** 31M (Gradium) - English text to speech, streamed as it's made, on
  NVIDIA GPUs and the Mac
- **Whisper Large** fine-tunes - KB-Whisper (Swedish), NB-Whisper (Norwegian),
  Røst v3 (Danish)

**Embeddings and reranking**

- **Qwen 3 Embedding** - 0.6B, 4B, 8B
- **EmbeddingGemma 2** - text, pictures and audio in one vector space, in over
  100 languages
- **Qwen 3 Reranker** - 0.6B, 4B, 8B
- **Nemotron 3.5 Embed** and **Rerank** (NVIDIA) - 8B; text and pictures of
  pages in one vector space. NVIDIA GPUs for now

## What it contains

**Serving.** Paged KV cache, continuous batching with chunked prefill, radix
prefix caching, and fair scheduling across concurrent sessions. The design
target is the agentic workload: several coding-agent sessions against one box,
long contexts, heavily shared prefixes.

**Several cards.** One server can split a model over two graphics cards of the
same kind that reach each other's memory (tensor parallelism): name both in its
config, `gpu = "1,3"`, or with `--gpu 1,3`. Hy4.1 Flash and Qwen 4 35B-A3B
split today. Any other model, or a pair of cards that cannot reach each other,
is refused at startup.

**Model formats.** GGUF and safetensors. Quantization covers the k-quant family,
Q8_0, MXFP4, native FP8 (E4M3) and block-scale FP4/NVFP4, dispatched per tensor
rather than per model, because real checkpoints mix types.

**Memory.** Paged KV with per-layer cache kinds, FP8 KV storage, KV offload to
host RAM and optionally to disk, MoE expert streaming from RAM for models larger
than VRAM, and will-it-fit estimation (please note this is not accurate and we plan to fix this)
that reports honestly instead of failing at load.

**APIs.** OpenAI chat completions (pictures, audio and video in), completions,
the Responses API, embeddings, image generations and edits, audio
transcriptions (live over the Realtime WebSocket too), translations and text to
speech, and the OpenAI and Anthropic batch APIs on the manager; Anthropic
messages and token counting; plus reranking, forced alignment, speaker
diarization, the `/v1/systemone` decision call, `/v1/tabular/predictions` for
NVIDIA's Kumo Tabular (with fitted table contexts that later calls reuse),
`/v1/masks` for SAM 3 (with sessions that track objects through video),
`/v1/segmentations` for maps such as TIC Forestry's, InsightFace Server's `/v1`
faces API (detection, recognition, galleries, a camera WebSocket and RTSP
monitors) with `/v1/mrz` for passports and ID cards, and a Model Context
Protocol surface. The runner publishes its own `/openapi.json`.

**Beyond text.** Vision models, some of which watch video too, image generation
and editing, speech transcription, translation and speaker diarization, text to
speech, embeddings of text, pictures and audio, reranking, calibrated decisions,
predictions on tables with NVIDIA's Kumo Tabular, object masks and tracking with
Meta's SAM 3, face detection and recognition with liveness and attributes,
passport and ID card reading, land-cover maps, and document extraction from PDF
and Office files.

**Studio.** A built-in web UI for downloading and managing models, running them,
comparing them side by side, and serving them. Beside the chat, which takes
pictures, audio and video and has a Live mode for models that both chat and
hear, it has a Reads page, where a decision model answers fixed questions about
a text, a Tables page, where Kumo Tabular fills in the missing column of a table
you paste or open, a Masks page, where SAM 3 outlines what you name in a picture
or a live camera feed, a Faces page for galleries of people, live camera matches
and reading passports and ID cards, an Embeddings page for trying an embedding
model hands-on, and Manage > Batches for watching batch jobs.

Side by side means across the boundary, not just within it: a model running on
your own box against one behind OpenRouter or any other OpenAI-compatible
endpoint, same prompt, same view.

![Comparing a local model with a cloud one](assets/studio-compare.gif)

## Status

Paddock is young and under active development.

- **Backends:** CUDA and Metal. The CUDA release kernel pack carries SASS for
  sm_86, sm_89, sm_100 and sm_120 on x64 and sm_121 on the DGX Spark; the build
  script can target more. The Metal backend (`crates/paddock-metal`, shaders in
  `packs/metal`) runs on Apple Silicon. There is no Vulkan or ROCm backend.
- **Platforms:** Windows and Linux on x64, Linux arm64 on the NVIDIA DGX Spark,
  and macOS on Apple Silicon with a native Swift app. Release downloads are
  available for all three platforms; macOS support is pre-release, as described above.
- **Models:** most modern families are supported, feel free to add support.

## What is pdfium doing in the project ?

To make it easier to work with PDF files in the Studio, and to let vision models receive
rendered pages automatically, we include pdfium to render PDFs to images.
This is an optional piece, added mostly as a convenience.

## What is siftx doing in the project ?

This is another repo of ours, [truespar/siftx](https://github.com/truespar/siftx), a metadata
and PDF extraction library in Rust, MIT/Apache 2.0. It lets us inject data a model cannot
otherwise see or process, in-process, rather than shelling out to a sub-process.

## What is Traverse doing in the project ?

Traverse is another repo of ours, [truespar/traverse](https://github.com/truespar/traverse),
open source under MIT/Apache 2.0. It is a graph database written in Rust, similar to Neo4j,
supporting openCypher and GQL. Traverse is compiled to a WASM version that is embedded and
can run in the Studio to create graphs or consume graphs; the Studio carries that build
under `studio/vendor/traverse`.

## What is Scriptor doing in the project ?

Scriptor is another repo of ours, [truespar/scriptor](https://github.com/truespar/scriptor),
open source under MIT/Apache 2.0. It is an OOXML editor and renderer in WASM. It lets LLMs
work with Word documents in the browser, viewing, understanding and editing them, with no
external shells. The Studio carries its browser packages (`core`, `vue` and the WebAssembly
build of the engine) under `studio/vendor/scriptor`, taken from that repository at the same
revision the Rust side pins; the `VERSION` file there records it.

## What is Lector doing in the project ?

Lector is another repo of ours, a WASM-based PDF viewer for the browser. It's going open source under
MIT/Apache 2.0 as part of our initiative that all our code will be open-source.
It's used in the Studio to offer better in-app viewing of PDFs. It also offers decryption, encryption,
signing, redaction, annotation and many other enterprise features common in advanced PDF viewers.
The Studio carries its `core`, `vue`, `utils` and `pdfium-wasm` packages under `studio/vendor/lector`,
already under the same licence.

## Building

The remaining prerequisites:

| | why |
|---|---|
| Rust, current stable | the toolchain file pins the channel, not a version |
| Node and npm | builds the Studio bundle embedded into `paddock` |
| cmake and a C/C++ compiler | the Opus codec is compiled from source at build time, by cmake; on Windows VS2022 covers it |
| CUDA toolkit 13.2 or newer | only for the kernel pack, not for `cargo build`; the Blackwell arches (sm_120, sm_121) use FP4 conversions that the 13.0 and 13.1 assemblers refuse |
| Windows: VS2022 | build from a `vcvars64` environment; `rc.exe` is also required |

Neither `siftx` nor `scriptor` is on crates.io, so cargo fetches them from GitHub at a
pinned revision. The first build needs network for that; nothing else does.

```sh
# 1. pdfium, a build input linked into paddock-runner: download our prebuilt
powershell -File packs/pdfium/fetch.ps1                 # Windows
bash packs/pdfium/fetch.sh                              # Linux

# 2. the Studio bundle, embedded by rust-embed
cd studio && npm ci && npm run build && cd ..

# 3. the binaries
cargo build --release -p paddock-manager -p paddock-runner
```

The fetch scripts read `packs/pdfium/prebuilt.json`, download our own build of
pdfium at the pin in `packs/pdfium/VERSION`, check the SHA-256 and stage the
library at `packs/pdfium/<platform>/`, where the build script looks for it.
They are idempotent, so they are safe to run on every build.

To build pdfium from source instead, `packs/pdfium/build/build-windows.ps1`
(native, needs depot_tools) and `packs/pdfium/build/build-linux.sh` (via
Docker) stage the same file; both take around 15 minutes. The Windows script
syncs the Chromium tree into a `pdfium-build` directory beside the checkout
(`-Root` puts it elsewhere).

The CUDA kernel pack is built separately, on purpose: the Rust build needs
neither a CUDA toolkit nor a GPU, and the pack is loaded over a stable C ABI at
runtime.

```sh
powershell -File packs/cuda/build.ps1              # every arch
powershell -File packs/cuda/build.ps1 -Arches 86   # just yours, much faster
bash packs/cuda/build.sh                           # Linux
```

Kernels are hand-written CUDA, with no Triton, no DSL and no Python anywhere in
the build. The sources are organised by domain under `packs/cuda/src/`, and
`pack.cu`'s include list is the one true order.

The Metal kernels in `packs/metal` are hand-written too and have no build step
of their own: their source is embedded in the Metal runner and compiled by the
system at startup. `packs/metal/README.md` says how the files are grouped.

### macOS

On Apple Silicon the app, the Rust library it embeds and the Metal runner build
together. From `apps/macos`:

```sh
bash ./scripts/check.sh        # format, tests, an optimized build
bash ./scripts/build-app.sh    # .build/Paddock.app
open .build/Paddock.app
```

`apps/macos/README.md` has the toolchain it needs, the supported chips and what
each check covers.

## Benchmarking

Use [aiperf](https://github.com/ai-dynamo/aiperf), NVIDIA's load generator, for
any number you intend to publish or to compare against another engine. It is
what users of every engine run, it treats every server as the same black box,
and it counts tokens on the client by re-tokenizing the visible stream, so a
result does not depend on what a server chooses to report. Our own comparison
boards are aiperf columns, one engine resident on the GPU at a time.

The repo also carries `paddock-bench` (`crates/paddock-bench`), an in-process
and HTTP harness. It is for engine work: timing a kernel change in isolation,
or a quick probe of a running server. Its numbers are not comparable to
anything outside this repo and we do not publish them.

**The scenario we run.** One YAML per cell. Engine, model, URL and tokenizer
enter through the environment, so the same file drives every engine. This is
`syn_128x128_c32`; the other cells change only the numbers under `prompts`,
`warmup` and `profiling`.

```yaml
schemaVersion: "2.0"
# prompt-generation seed: 7 plus the rep number, the same on every engine
randomSeed: ${PDK_PROMPT_SEED:7}

benchmark:
  model: ${PDK_MODEL:gemma-4-31B-it-Q8_0}
  endpoint:
    url: ${PDK_URL:http://localhost:11660}
    type: chat
    streaming: true
    timeout: 600.0
    extra:
      ignore_eos: true
      temperature: 0.7
      seed: 7                 # sampling seed, pinned on every engine
  tokenizer:
    name: ${PDK_TOKENIZER:google/gemma-4-31B-it}
  dataset:
    type: synthetic
    entries: 256              # unique prompt pool, larger than warmup + profiling
    prompts:
      isl: {mean: 128, stddev: 0}
      osl: {mean: 128, stddev: 0}
      corpus: coding
  warmup:
    type: concurrency
    requests: 32              # 1x concurrency
    concurrency: 32
  profiling:
    type: concurrency
    requests: 192             # 6x concurrency
    concurrency: 32
  artifacts:
    dir: ./artifacts/syn_128x128_c32
    summary: [json]
    records: [jsonl]
```

| cell | prompt / output tokens | concurrency | what it weighs |
|---|---|---|---|
| `syn_128x128_c{1,8,16,32,64,96,128}` | 128 / 128 | 1 to 128 | decode, batching, the scheduler |
| `syn_2048x128_c32` | 2048 / 128 | 32 | prefill |
| `syn_128x2048_c32` | 128 / 2048 | 32 | long decode |
| `syn_1024x1024_c{1,8}` | 1024 / 1024 | 1, 8 | balanced |
| `syn_8192x1024_c8` | 8192 / 1024 | 8 | long prompts |
| `imax_chat_1k1k_c32` | 1024 / 1024 | 32 | InferenceMAX chat |
| `imax_reason_1k8k_c8` | 1024 / 8192 | 8 | InferenceMAX reasoning |
| `imax_sum_8k1k_c8` | 8192 / 1024 | 8 | InferenceMAX summarization |
| `smoke_128x128_c4` | 128 / 128 | 4 | a regression smoke test, not a board cell |

**The commands.** Serve, then run the cell against the server. `max_batch` must
be at least the cell's concurrency and `max_ctx` must hold its prompt plus its
output.

```sh
# the server under test
paddock-runner --model <model>.gguf --kernel-pack packs/cuda/build/pd-cuda-sm86.dll \
  --port 11660 --max-batch 32 --max-ctx 8192

# the client, once per rep with its own prompt seed. The tokenizer must be the
# served model's own; aiperf takes a Hugging Face name or a local directory.
PDK_MODEL=<served id> PDK_URL=http://localhost:11660 PDK_TOKENIZER=<tokenizer> \
PDK_PROMPT_SEED=8 \
  aiperf profile --config syn_128x128_c32.yaml --artifact-dir out/syn_128x128_c32 --ui simple
```

We read `output_token_throughput.avg`, `time_to_first_token.p50` and
`inter_token_latency.p50` from `profile_export_aiperf.json` in the artifact
directory, and quote the median across reps.

## Licence

Paddock is dual-licensed under the [MIT licence](LICENSE-MIT) and the
[Apache Licence 2.0](LICENSE-APACHE), at your option. See [LICENSE](LICENSE).

Third-party components remain under their own licences, collected in
[THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).

Where code is inspired by someone else's work, they are credited in the comments that apply.

## Principles

1. **No silent failures.** Context truncation is an error, not a trim. You can
   always see what is on the GPU, which quantization, and which context length.
2. **Your models, plainly stored.** Standard GGUF in visible paths. Import in
   place, export freely, no lock-in.
3. **Honest estimation.** Will-it-fit math across VRAM, RAM and MoE splits that
   tells the truth, including when the truth is no.
4. **Honest naming.** Models and quantizations are labelled for what they are.
5. **Local means local.** No account for the local path, ever.
6. **Secure by default.** Authenticated network API, signed updates,
   memory-safe parsers.
7. **Upstream citizenship.** Loud attribution, licence notices shipped with
   every artifact, fixes contributed back.
