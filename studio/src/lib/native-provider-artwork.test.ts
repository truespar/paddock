import { describe, expect, it } from 'vitest'
import vendorLogo from '../components/manage/VendorLogo.vue?raw'
import prismLogo from '../../../apps/macos/Sources/PaddockUI/Resources/PrismML.svg?raw'
import alephLogo from '../../../apps/macos/Sources/PaddockUI/Resources/AlephAlpha.svg?raw'
import openbmbLogo from '../../../apps/macos/Sources/PaddockUI/Resources/OpenBMB.svg?raw'
import ticLogo from '../../../apps/macos/Sources/PaddockUI/Resources/IntelligenceCompany.svg?raw'
import recursiveLogo from '../../../apps/macos/Sources/PaddockUI/Resources/Recursive.svg?raw'
import ricursiveLogo from '../../../apps/macos/Sources/PaddockUI/Resources/Ricursive.svg?raw'
import gradiumLogo from '../../../apps/macos/Sources/PaddockUI/Resources/Gradium.svg?raw'
import mistralLogo from '../../../apps/macos/Sources/PaddockUI/Resources/Mistral.svg?raw'
import cohereLogo from '../../../apps/macos/Sources/PaddockUI/Resources/Cohere.svg?raw'
import catalog from '../../../crates/paddock-manager/models.toml?raw'
import nativeArtwork from '../../../apps/macos/Sources/PaddockUI/ProviderArtwork.swift?raw'
import kblabWeb from '../assets/kblab.svg?raw'
import kblabNative from '../../../apps/macos/Sources/PaddockUI/Resources/KBLab.svg?raw'
import lightonWeb from '../assets/lighton.svg?raw'
import tencentWeb from '../assets/tencent-hy.svg?raw'
import tencentNative from '../../../apps/macos/Sources/PaddockUI/Resources/TencentHy.svg?raw'
import lightonNative from '../../../apps/macos/Sources/PaddockUI/Resources/LightOn.svg?raw'
import unifaceWeb from '../assets/uniface.svg?raw'
import unifaceNative from '../../../apps/macos/Sources/PaddockUI/Resources/UniFace.svg?raw'
import convaiWeb from '../assets/convai.png?raw'
import convaiNative from '../../../apps/macos/Sources/PaddockUI/Resources/ConvAI.png?raw'
import thinkingWeb from '../assets/thinking-machines.png?raw'
import thinkingNative from '../../../apps/macos/Sources/PaddockUI/Resources/ThinkingMachines.png?raw'

// Marks inlined in VendorLogo.vue that the macOS app ships as its own SVG
// file: the geometry must be the same paths in the same frame on both sides.
const SHARED = [
  { vendor: 'Prism ML', file: 'PrismML', svg: prismLogo, paths: 4, viewBox: '0 0 36.2855 29.7604' },
  { vendor: 'Aleph Alpha', file: 'AlephAlpha', svg: alephLogo, paths: 5, viewBox: '580 138 761 805' },
  // the square tile, themed in the Studio (two classes), so no currentColor
  {
    vendor: 'The Intelligence Company',
    file: 'IntelligenceCompany',
    svg: ticLogo,
    paths: 3,
    viewBox: '0 0 61 61',
    ink: false,
  },
  { vendor: 'Recursive', file: 'Recursive', svg: recursiveLogo, paths: 1, viewBox: '3.44 3.81 27 27' },
  { vendor: 'Ricursive', file: 'Ricursive', svg: ricursiveLogo, paths: 4, viewBox: '-1 -4.38 43.3 43.3' },
  { vendor: 'Gradium', file: 'Gradium', svg: gradiumLogo, paths: 2, viewBox: '-1.1 -5.04 30 30' },
  // two-tone in the Studio (a themed class + a fixed cyan), so no currentColor
  { vendor: 'OpenBMB', file: 'OpenBMB', svg: openbmbLogo, paths: 2, viewBox: '0 0 28 28', ink: false },
  // the full-color pixel M: its brand colors on both sides
  { vendor: 'Mistral', file: 'Mistral', svg: mistralLogo, paths: 10, viewBox: '0 0 21 15', ink: false },
  // three colored shapes, the green themed in the Studio
  { vendor: 'Cohere', file: 'Cohere', svg: cohereLogo, paths: 3, viewBox: '0.25 0 20 20', ink: false },
]

const paths = (svg: string) => [...svg.matchAll(/\sd="([^"]+)"/g)].map((match) => match[1])

for (const mark of SHARED) {
  describe(`${mark.vendor} provider artwork parity`, () => {
    it('shares the official emblem geometry between Studio and macOS', () => {
      const webMark = vendorLogo.match(
        new RegExp(`<svg\\s+v-else-if="vendor === '${mark.vendor}'"[\\s\\S]*?</svg>`),
      )?.[0]
      expect(webMark).toBeDefined()
      expect(paths(mark.svg)).toHaveLength(mark.paths)
      expect(paths(webMark!)).toEqual(paths(mark.svg))
      const viewBox = mark.svg.match(/viewBox="([^"]+)"/)?.[1]
      expect(viewBox).toBe(mark.viewBox)
      expect(webMark).toContain(`viewBox="${viewBox}"`)
      if (mark.ink !== false) expect(webMark).toContain('fill="currentColor"')
      expect(webMark).toContain(`aria-label="${mark.vendor}"`)
    })

    it('bundles the native mark locally under the registry vendor name', () => {
      expect(nativeArtwork).toContain(`"${mark.vendor}": "${mark.file}"`)
      expect(mark.svg).not.toMatch(/<(?:script|image|foreignObject)\b|\bhref\s*=/i)
    })
  })
}

// Full-color marks shipped as files on both sides (an <img> asset in the
// Studio, a bundled resource on macOS): the same bytes, mapped under the
// registry vendor name, and rendered from their own luminance on macOS -
// an alpha template would flatten each to a plain shape.
// The PNGs are the makers that publish no vector mark (ConvAI Innovations);
// Thinking Machines' wordmark is an alpha mask, so macOS tints it like the
// monochrome SVGs instead (template: true).
const COPIED = [
  { vendor: 'KBLab', file: 'KBLab', web: kblabWeb, native: kblabNative },
  { vendor: 'LightOn', file: 'LightOn', web: lightonWeb, native: lightonNative },
  { vendor: 'Tencent', file: 'TencentHy', web: tencentWeb, native: tencentNative },
  { vendor: 'UniFace', file: 'UniFace', web: unifaceWeb, native: unifaceNative },
  { vendor: 'ConvAI Innovations', file: 'ConvAI', web: convaiWeb, native: convaiNative, png: true },
  {
    vendor: 'Thinking Machines',
    file: 'ThinkingMachines',
    web: thinkingWeb,
    native: thinkingNative,
    png: true,
    template: true,
  },
]

for (const mark of COPIED) {
  describe(`${mark.vendor} provider artwork copy`, () => {
    it('ships the same file in the Studio and the macOS app', () => {
      expect(mark.native.length).toBeGreaterThan(0)
      expect(mark.native).toBe(mark.web)
      if (!mark.png) expect(mark.web).not.toMatch(/<(?:script|image|foreignObject)\b|\bhref\s*=/i)
      expect(vendorLogo).toContain(`v-else-if="vendor === '${mark.vendor}'"`)
    })

    it('maps the registry vendor name and keeps its colors natively', () => {
      expect(nativeArtwork).toContain(`"${mark.vendor}": "${mark.file}"`)
      if (mark.template) expect(nativeArtwork).not.toMatch(new RegExp(`vendor != "${mark.vendor}"`))
      else expect(nativeArtwork).toMatch(new RegExp(`vendor != "${mark.vendor}"`))
    })
  })
}

// A square tile is paint on an opaque ground: macOS must keep its colors too.
describe('The Intelligence Company square tile', () => {
  it('keeps its colors natively', () => {
    expect(nativeArtwork).toMatch(/vendor != "The Intelligence Company"/)
  })
})

// Mistral's pixel M is its five brand colors: same fills on both sides, kept natively.
describe('Mistral full-color mark', () => {
  it('keeps its brand colors in the Studio and natively', () => {
    const fills = (svg: string) => [...svg.matchAll(/fill="(#[0-9A-F]{6})"/g)].map((m) => m[1])
    const webMark = vendorLogo.match(/<svg\s+v-else-if="vendor === 'Mistral'"[\s\S]*?<\/svg>/)?.[0]
    expect(webMark).toBeDefined()
    expect(fills(webMark!)).toEqual(fills(mistralLogo))
    expect(new Set(fills(mistralLogo))).toEqual(new Set(['#FFAF01', '#FF8204', '#FA500F', '#E61300', '#C4001D']))
    expect(nativeArtwork).toMatch(/vendor != "Mistral"/)
  })
})

// Every maker in the catalog has its own mark - none falls to the letter
// badge, which is for cloud-model makers the Studio has no artwork for.

describe('catalog vendor marks', () => {
  it('draws every vendor in models.toml', () => {
    const vendors = [...new Set([...catalog.matchAll(/^vendor = "([^"]+)"/gm)].map((m) => m[1]))]
    expect(vendors.length).toBeGreaterThan(10)
    const missing = vendors.filter(
      (v) => !vendorLogo.includes(`vendor === '${v}'`) && !new RegExp(`^\\s+'?${v}'?: si\\w+,$`, 'm').test(vendorLogo),
    )
    expect(missing).toEqual([])
  })
})
