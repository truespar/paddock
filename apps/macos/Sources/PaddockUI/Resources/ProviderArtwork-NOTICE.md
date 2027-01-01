# Provider artwork

Reused from Paddock web Studio on 2026-09-13. These are provider identities,
not Paddock artwork or an endorsement. Marks retain their respective owners.
No new runtime icon package or network dependency is introduced.

`studio/src/components/manage/VendorLogo.vue` supplies Qwen (Alibaba), OpenAI,
Poolside, IBM, NB AI-Lab and CoRal Project (Alexandra Institute). Vue bindings
become static SVG attributes; Poolside IDs are file-local. Path geometry and
aspect ratios are unchanged. See that component for original asset attribution.
Google and KBLab are exact copies of `studio/src/assets/google-g.svg` and
`studio/src/assets/kblab.svg`. Native views supply monochrome ink; KBLab retains
its original luminance, since an alpha template would erase its internal art.

Prism ML (2026-09-21) uses the emblem from the official prismml.com header
wordmark, shared with `VendorLogo.vue`. The first four paths are unchanged;
the viewBox is cropped to the emblem and native views supply monochrome ink.
Source: https://cdn.prod.website-files.com/697a3312d33c2cc715ec3899/69961847735f3ec32aafc18e_prism-logo.svg
The mark remains Prism ML's property.

Aleph Alpha (2026-10-07, the Kolibri models' maker) uses the emblem from the
official aleph-alpha.com header, shared with `VendorLogo.vue`. Its five paths
and viewBox are unchanged; the file keeps its original #171717 fill and native
views supply monochrome ink.
Source: https://aleph-alpha.com/_astro/logo-bm.C1UmWdTa_ZKMPHl.svg
The mark remains Aleph Alpha's property.

OpenBMB (2026-10-10, MiniCPM's maker) and The Intelligence Company (2026-10-10,
TIC Forestry's maker) are converted from `VendorLogo.vue`, where their sources
are recorded (openbmb.cn's own favicon.svg; the company's BIMI verified-mark
SVG). Path geometry and viewBoxes are unchanged; OpenBMB's themed blue becomes
its light-theme #315efe beside the unchanged #00D3ED, TIC's currentColor its
source black. Native views supply monochrome ink. The marks remain their
owners' property.

LightOn (2026-10-10, the LightOnOCR-3 models' maker) is the official square
emblem lighton.ai serves as its site icon, an exact copy of
`studio/src/assets/lighton.svg`. Full color (gradient disc, white starburst),
so like KBLab it keeps its original luminance rather than an alpha template.
Source: https://www.lighton.ai/icon.svg
The mark remains LightOn's property.

Tencent (2027-01-01, the Hy4.1 Flash maker) is the Hy emblem of Tencent's own
model site, an exact copy of `studio/src/assets/tencent-hy.svg`. Full color
(four blues and a light grey), so it keeps its colors natively.
Source: https://cdn-front.hy.tencent.com/logo.svg
The mark remains Tencent's property.

The Intelligence Company's mark became its square tile on 2026-11-30: the
light-theme variant tic.io serves in its header (a #1f1f1f tile, the glyph in
white), path geometry and the 61 x 61 frame unchanged, the clip trimming the
glyph's last 0.0001 left off. Opaque paint on a tile, so it keeps its colors
rather than an alpha template. The Studio also uses the dark-theme variant.
Sources: https://tic.io/images/logo_light.svg, https://tic.io/images/logo_dark.svg

Added 2026-11-30, each shared with `VendorLogo.vue` (sources recorded there
too); the marks remain their owners' property:

- Recursive (Flint): the emblem path of recursive.com's header logo, unchanged,
  the wordmark left off; monochrome, native views supply the ink.
  Source: https://recursive.com/
- Ricursive (Ripple): the four emblem paths of ricursive.com's header logo,
  unchanged, the wordmark left off; monochrome. Source: https://www.ricursive.com/
- Gradium (Phonon): gradium.ai's compact "Gr" mark, paths unchanged, the frame
  cropped square; monochrome.
  Source: https://gradium.ai/_next/static/media/logo-gr.4f1eddb0.svg
- UniFace (the faces bundle): the project's own square icon, an exact copy of
  `studio/src/assets/uniface.svg`; full color, so no template.
  Source: https://github.com/yakhyo/uniface/blob/main/.github/logos/icon/uniface-icon.svg
- Thinking Machines (Inkling): no vector mark is published; the stacked
  wordmark of the lab's Hugging Face avatar, cropped to the words as an alpha
  mask PNG (an exact copy of `studio/src/assets/thinking-machines.png`), tinted
  like the monochrome marks. Source: https://huggingface.co/thinkingmachines
- ConvAI Innovations (Laya): a raster logo only - convaiinnovations.com's
  Logo.png with its caption cropped off, 128 px (an exact copy of
  `studio/src/assets/convai.png`); full color, so no template.
  Source: https://convaiinnovations.com/Logo.png

Mistral (2026-12-25, the Mistral 5 Nano maker; also the cloud models' mark)
is the full-color pixel "M" from the official mistral.ai header, shared with
`VendorLogo.vue`: its ten paths, fills and 21 x 15 viewBox unchanged. Full
color, so it keeps its colors rather than an alpha template. It replaces the
monochrome simple-icons mark used before.
Source: https://mistral.ai/
The mark remains Mistral AI's property.

Cohere (2026-12-26, the Cohere Transcribe 2 maker) is the three-shape emblem
from the official cohere.com header logo, shared with `VendorLogo.vue`: its
three paths and fills unchanged, the wordmark beside it left off, framed in a
square 20 x 20 viewBox around the shapes. The Studio lifts the deep green on
its dark theme; this file keeps the source colors. Full color, so it keeps
its colors rather than an alpha template.
Source: https://cohere.com/logo.svg
The mark remains Cohere's property.

The following SVGs are copied from Studio's installed simple-icons 16.28.0.
The package's full license and disclaimer are bundled as
`SimpleIcons-LICENSE.md` and `SimpleIcons-DISCLAIMER.md`. Package CC0 is not a
blanket license for the brands; source and per-icon metadata follow.

- Anthropic: https://www.anthropic.com
- DeepSeek: https://www.deepseek.com
- Meta: https://www.meta.com — guidelines: https://www.facebook.com/brand/resources/meta/company-brand
- NVIDIA: https://www.nvidia.com/en-us
- Xiaomi: https://www.mi.com/global
- Moonshot AI: https://www.moonshot.cn
- Perplexity: https://www.perplexity.ai
- Baidu: https://www.baidu.com
- ByteDance: https://www.bytedance.com
- PaddlePaddle: https://www.paddlepaddle.org.cn/en
- MiniMax: https://github.com/MiniMax-AI/MiniMax-01/blob/57cf223b177e99636c7711a0f179e9fdc9c38e8a/figures/minimax.svg — license metadata: {"type":"custom","url":"https://github.com/simple-icons/simple-icons/pull/13982#issuecomment-3531627803"}
- Hugging Face: https://huggingface.co/brand — guidelines: https://huggingface.co/brand
- OpenRouter: https://openrouter.ai
- Cloudflare (2026-10-03): https://www.cloudflare.com/logo/ — guidelines: https://www.cloudflare.com/trademark/

Search-provider controls (2026-09-16) reuse Exa and Firecrawl path geometry from
`studio/src/components/manage/SearchLogo.vue`, the Tavily SVG from
`studio/src/assets/tavily.svg`, and Brave from the same installed simple-icons
package (https://brave.com). Perplexity reuses the existing mark above. Native
search controls and result cards use SearchLogo.vue's brand colours (including
its light/dark Exa blue) and Tavily's original badge. Model-maker avatars remain
neutral. No new icon dependency or remote fetch.
