<script setup lang="ts">
// A document: a passport's or ID card's machine readable zone (the faces
// bundle's `mrz` add-on) - from a picture (drop, paste or choose; POST
// /v1/mrz), or from the camera, read a few times a second on the camera
// socket and taken the moment every check digit holds. The zone is drawn
// over the picture; beside it the lines as read with each character's
// confidence, the check digits, any correction they allowed, and the
// fields. Nothing is kept: the picture and the read stay in this page.
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import type { AddonStatus, FacesApi, MrzResult } from '@/lib/faces'
import { useFaceStream } from '@/composables/useFaceStream'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import Select from '@/components/ui/Select.vue'

const props = defineProps<{ api: FacesApi }>()
const emit = defineEmits<{ addons: [] }>()
const toasts = useToastsStore()

// the add-on must be on for either way in
const addon = ref<AddonStatus | null>(null)
const addonKnown = ref(false)
async function loadAddon(): Promise<void> {
  try {
    addon.value = await props.api.addon('mrz')
  } catch {
    addon.value = null
  } finally {
    addonKnown.value = true
  }
}

type Mode = 'picture' | 'camera'
const mode = ref<Mode>('picture')
const pic = shallowRef<HTMLCanvasElement | null>(null)
const result = ref<MrzResult | null>(null)
const busy = ref(false)
const file = ref<HTMLInputElement | null>(null)
const frame = ref<HTMLDivElement | null>(null)
const view = ref<HTMLCanvasElement | null>(null)

async function load(blob: Blob): Promise<void> {
  busy.value = true
  result.value = null
  try {
    const bmp = await createImageBitmap(blob)
    const c = document.createElement('canvas')
    c.width = bmp.width
    c.height = bmp.height
    c.getContext('2d')?.drawImage(bmp, 0, 0)
    pic.value = c
    result.value = await props.api.mrz(blob)
    await nextTick()
    draw()
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The document was not read', description: e instanceof Error ? e.message : String(e) })
  } finally {
    busy.value = false
  }
}

/** The zone's outline over a picture drawn at scale `k`. */
function outline(g: CanvasRenderingContext2D, r: MrzResult | null, k: number): void {
  if (!r?.region) return
  g.save()
  g.lineWidth = 3
  g.strokeStyle = r.valid ? '#22c55e' : '#f59e0b'
  g.fillStyle = r.valid ? 'rgba(34, 197, 94, 0.12)' : 'rgba(245, 158, 11, 0.12)'
  g.beginPath()
  r.region.forEach(([x, y], i) => (i ? g.lineTo(x * k, y * k) : g.moveTo(x * k, y * k)))
  g.closePath()
  g.fill()
  g.stroke()
  g.restore()
}

/** The picture at the stage's width (never up), the zone over it. */
function draw(): void {
  const c = view.value
  const p = pic.value
  if (!c || !p) return
  const room = frame.value?.clientWidth || p.width
  const k = Math.min(1, room / p.width, (window.innerHeight * 0.72) / p.height)
  const w = p.width * k
  const h = p.height * k
  const dpr = window.devicePixelRatio || 1
  c.width = Math.round(w * dpr)
  c.height = Math.round(h * dpr)
  c.style.width = `${w}px`
  c.style.height = `${h}px`
  const g = c.getContext('2d')
  if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.drawImage(p, 0, 0, w, h)
  outline(g, result.value, k)
}

// -- the camera: frames at 1600 on the long side (the zone's characters need
// the pixels), the zone read 4 times a second; the first valid read is taken
const cameraOk = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && window.isSecureContext
const cam = useFaceStream((message) => toasts.push({ tone: 'bad', title: 'The camera stream stopped', description: message }), 1600)
const { video, status, statusText, devices, deviceId, running } = cam
const overlay = ref<HTMLCanvasElement | null>(null)
const live = ref<MrzResult | null>(null)
const deviceOptions = computed(() =>
  devices.value.filter((d) => d.deviceId).map((d, i) => ({ value: d.deviceId, label: d.label || `Camera ${i + 1}` })),
)
const deviceSel = computed<string | number>({
  get: () => deviceId.value,
  set: (v) => void cam.open(String(v)),
})
async function scan(): Promise<void> {
  if (running.value) {
    cam.stop()
    return
  }
  pic.value = null
  result.value = null
  live.value = null
  if (status.value !== 'ready') await cam.open(deviceId.value || undefined)
  if (status.value === 'ready') cam.start(props.api.streamUrl('', 8, 4))
}
watch(cam.frame, (f) => {
  if (!f?.mrz) return
  live.value = f.mrz
  drawLive(f.width)
  const shot = cam.answered.value
  if (f.mrz.valid && shot) {
    // taken: the frame it was read on, and the read
    pic.value = shot
    result.value = f.mrz
    cam.close()
    void nextTick(draw)
  }
})
/** The latest read's zone over the video. */
function drawLive(sentWidth: number): void {
  const c = overlay.value
  const v = video.value
  if (!c || !v || !v.videoWidth) return
  const w = c.clientWidth
  const h = c.clientHeight
  const dpr = window.devicePixelRatio || 1
  c.width = Math.round(w * dpr)
  c.height = Math.round(h * dpr)
  const g = c.getContext('2d')
  if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)
  // the video sits letterboxed (object-fit: contain) in the box
  const s = Math.min(w / v.videoWidth, h / v.videoHeight)
  g.translate((w - v.videoWidth * s) / 2, (h - v.videoHeight * s) / 2)
  outline(g, live.value, (v.videoWidth / sentWidth) * s)
}
// a mode starts empty: the camera's own frames, or a picture to choose
watch(mode, () => {
  cam.close()
  pic.value = null
  result.value = null
  live.value = null
})

let seen: ResizeObserver | null = null
onMounted(() => {
  void loadAddon()
  window.addEventListener('paste', onPaste)
  if (frame.value) {
    seen = new ResizeObserver(() => draw())
    seen.observe(frame.value)
  }
})
onUnmounted(() => {
  window.removeEventListener('paste', onPaste)
  seen?.disconnect()
})
function onFile(e: Event): void {
  const f = (e.target as HTMLInputElement).files?.[0]
  if (f) void load(f)
}
function onDrop(e: DragEvent): void {
  const f = e.dataTransfer?.files?.[0]
  if (f) void load(f)
}
function onPaste(e: ClipboardEvent): void {
  if (mode.value !== 'picture') return
  const item = [...(e.clipboardData?.items ?? [])].find((x) => x.type.startsWith('image/'))
  const f = item?.getAsFile()
  if (f) void load(f)
}

// -- the read, as the side shows it
const shown = computed(() => result.value ?? (running.value ? live.value : null))
const FIELDS: [string, string][] = [
  ['document_code', 'Document'],
  ['issuing_state', 'Issuing state'],
  ['document_number', 'Number'],
  ['nationality', 'Nationality'],
  ['surnames', 'Surnames'],
  ['given_names', 'Given names'],
  ['birth_date', 'Birth date'],
  ['sex', 'Sex'],
  ['expiry_date', 'Expiry date'],
  ['optional_data', 'Optional data'],
  ['optional_data_2', 'Optional data 2'],
]
const CHECKS: [string, string][] = [
  ['document_number', 'Document number'],
  ['birth_date', 'Birth date'],
  ['expiry_date', 'Expiry date'],
  ['optional_data', 'Optional data'],
  ['composite', 'Composite'],
]
const REASONS: Record<string, string> = {
  digit: 'a letter where only a digit stands',
  document_number: 'the document number, by its check digit',
  optional_data: 'the personal number, by its check digit',
  filler: 'a filler',
}
/** YYMMDD as a date to read (the century left open: the zone does not say). */
function date(v?: string): string {
  return v && /^\d{6}$/.test(v) ? `${v.slice(4, 6)}.${v.slice(2, 4)}.${v.slice(0, 2)}` : v || '-'
}
/** the character pointed at: (line, position) */
const hover = ref<[number, number] | null>(null)
function tone(c: number): string {
  return c < 0.5 ? 'dc__ch--bad' : c < 0.8 ? 'dc__ch--warn' : ''
}
</script>

<template>
  <div class="fx-body" @dragover.prevent @drop.prevent="mode === 'picture' && onDrop($event)">
    <section class="fx-stage">
      <div class="fx-bar dc__modes">
        <button class="pk-btn pk-btn--sm" :class="{ 'pk-btn--primary': mode === 'picture' }" type="button" @click="mode = 'picture'">
          <Icon name="image" :size="14" /> Picture
        </button>
        <button
          class="pk-btn pk-btn--sm"
          :class="{ 'pk-btn--primary': mode === 'camera' }"
          type="button"
          :disabled="!cameraOk"
          @click="mode = 'camera'"
        >
          <Icon name="webcam" :size="14" /> Camera
        </button>
      </div>

      <div v-if="addonKnown && !addon?.enabled" class="fx-drop">
        <Icon name="id-card" :size="32" />
        <p class="fx-drop-title">{{ addon?.installed ? 'The MRZ add-on is off' : 'This bundle has no MRZ models' }}</p>
        <p class="fx-muted">
          {{
            addon?.installed
              ? addon.configured_enabled
                ? 'It is on from the next start - restart the endpoint in Add-ons.'
                : 'Turn it on in Add-ons; it applies when the endpoint next starts.'
              : 'Pull the Faces bundle again to get them.'
          }}
        </p>
        <button v-if="addon?.installed" class="pk-btn" type="button" @click="emit('addons')">
          <Icon name="sliders" :size="14" /> Add-ons
        </button>
      </div>

      <template v-else-if="mode === 'picture' || pic">
        <div ref="frame" class="dc__frame">
          <div v-if="!pic" class="fx-drop fx-drop--click" @click="file?.click()">
            <Icon name="id-card" :size="32" />
            <p class="fx-drop-title">Drop a photo of the document here</p>
            <p class="fx-muted">A passport's photo page or an ID card's back - paste one, or click to choose a file.</p>
          </div>
          <canvas v-show="pic" ref="view" class="dc__view" />
        </div>
        <div class="fx-bar">
          <button v-if="mode === 'picture'" class="pk-btn" type="button" @click="file?.click()">
            <Icon name="upload" :size="14" /> {{ pic ? 'Another picture' : 'Choose a picture' }}
          </button>
          <button v-else class="pk-btn pk-btn--primary" type="button" @click="scan">
            <Icon name="webcam" :size="14" /> Scan again
          </button>
          <span v-if="busy" class="fx-stat">Reading...</span>
          <span v-else-if="result?.processing_ms" class="fx-stat">{{ result.processing_ms.toFixed(0) }} ms</span>
          <input ref="file" type="file" accept="image/*" hidden @change="onFile" />
        </div>
      </template>

      <template v-else>
        <div class="dc__cam">
          <video ref="video" class="dc__feed" autoplay muted playsinline />
          <canvas ref="overlay" class="dc__feed dc__overlay" />
          <div v-if="status !== 'ready'" class="dc__cover">
            <Icon :name="status === 'starting' ? 'webcam' : 'webcam-off'" :size="24" />
            <p>{{ statusText || (status === 'starting' ? 'Turning on the camera...' : 'Hold the photo page in view and start scanning.') }}</p>
            <Select v-if="status === 'failed' && deviceOptions.length > 1" v-model="deviceSel" placeholder="Choose a camera" :options="deviceOptions" />
          </div>
          <span v-if="running" class="dc__pill"><span class="dc__dot" />looking for the zone</span>
        </div>
        <div class="fx-bar">
          <button class="pk-btn" :class="running ? '' : 'pk-btn--primary'" type="button" :disabled="status === 'starting'" @click="scan">
            <Icon :name="running ? 'stop' : 'play'" :size="14" /> {{ running ? 'Stop' : 'Start scanning' }}
          </button>
          <template v-if="status === 'ready' && deviceOptions.length > 1">
            <Select v-model="deviceSel" :options="deviceOptions" />
          </template>
          <span v-if="running" class="fx-stat">taken the moment every check digit holds</span>
        </div>
      </template>
    </section>

    <aside class="fx-side">
      <section class="fx-card">
        <div class="fx-row">
          <span class="fx-label">Machine readable zone</span>
          <span v-if="shown?.found" class="fx-muted">{{ shown.format }} · turned {{ shown.rotation }}°</span>
        </div>
        <p v-if="!shown" class="fx-muted">
          {{ mode === 'picture' ? 'Read a picture to see its zone here.' : 'Scan with the camera to see the zone here.' }}
        </p>
        <p v-else-if="!shown.found" class="fx-muted">No machine readable zone in view.</p>
        <template v-else>
          <p class="dc__verdict" :class="shown.valid ? 'dc__verdict--ok' : 'dc__verdict--warn'">
            <Icon :name="shown.valid ? 'check-circle' : 'alert-triangle'" :size="15" />
            {{ shown.valid ? 'Valid - every check digit holds' : 'A check digit fails - take another picture' }}
          </p>
          <div class="dc__lines" aria-label="The zone as read">
            <div v-for="(l, li) in shown.lines" :key="li" class="dc__line">
              <span
                v-for="(ch, ci) in l.split('')"
                :key="ci"
                class="dc__ch"
                :class="tone(shown.confidence[li]?.[ci] ?? 1)"
                @mouseenter="hover = [li, ci]"
                @mouseleave="hover = null"
                >{{ ch }}</span
              >
            </div>
          </div>
          <p class="fx-muted dc__legend">
            <template v-if="hover">
              Line {{ hover[0] + 1 }}, position {{ hover[1] + 1 }}:
              {{ ((shown.confidence[hover[0]]?.[hover[1]] ?? 0) * 100).toFixed(1) }}% certain
            </template>
            <template v-else>Amber and red characters were read with less certainty - point at one for its figure.</template>
          </p>
        </template>
      </section>

      <section v-if="shown?.found && shown.fields" class="fx-card">
        <span class="fx-label">Fields</span>
        <dl class="fx-kv">
          <template v-for="[k, label] in FIELDS" :key="k">
            <template v-if="shown.fields[k] !== undefined">
              <dt>{{ label }}</dt>
              <dd>{{ k.endsWith('_date') ? date(shown.fields[k]) : shown.fields[k] || '-' }}</dd>
            </template>
          </template>
        </dl>
      </section>

      <section v-if="shown?.found && shown.check_digits" class="fx-card">
        <span class="fx-label">Check digits</span>
        <ul class="dc__checks">
          <template v-for="[k, label] in CHECKS" :key="k">
            <li v-if="shown.check_digits[k] != null" :class="shown.check_digits[k] ? 'dc__ok' : 'dc__bad'">
              <Icon :name="shown.check_digits[k] ? 'check' : 'x-circle'" :size="13" /> {{ label }}
            </li>
          </template>
        </ul>
        <template v-if="shown.corrected.length">
          <span class="fx-label">Corrected</span>
          <ul class="dc__fixes">
            <li v-for="(c, i) in shown.corrected" :key="i">
              line {{ c.line }}, position {{ c.position }}: read <code>{{ c.read || '-' }}</code>, used
              <code>{{ c.used || '-' }}</code> ({{ REASONS[c.reason] ?? c.reason }})
            </li>
          </ul>
        </template>
      </section>

      <p class="fx-muted dc__note">
        <Icon name="lock" :size="12" /> Nothing is stored or logged - the picture and the read stay in this page.
      </p>
    </aside>
  </div>
</template>

<style scoped>
.dc__modes {
  margin-bottom: 8px;
}
.dc__frame {
  width: 100%;
}
.dc__view {
  display: block;
  margin: 0 auto;
  border-radius: var(--pk-radius-md);
}
.dc__cam {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  max-height: 68vh;
  border-radius: var(--pk-radius-md);
  overflow: hidden;
  background: #000;
}
.dc__feed {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.dc__overlay {
  pointer-events: none;
}
.dc__cover {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 16px;
  text-align: center;
  color: #d0d4da;
  background: rgba(10, 12, 16, 0.6);
}
.dc__cover p {
  max-width: 520px;
  margin: 0;
}
.dc__pill {
  position: absolute;
  top: 10px;
  right: 10px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: var(--pk-font-size-xs, 0.72rem);
  font-family: var(--pk-font-mono, monospace);
  color: #fff;
  background: rgba(10, 12, 16, 0.74);
}
.dc__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #f59e0b;
}
.dc__verdict {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  font-weight: 600;
}
.dc__verdict--ok {
  color: var(--pk-status-success);
}
.dc__verdict--warn {
  color: var(--pk-status-warning, #b45309);
}
/* the zone as printed: OCR-B's fixed pitch, one character a cell, sized so
   a passport's 44 fit the card's width */
.dc__lines {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 8px;
  overflow-x: auto;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
  container-type: inline-size;
  font-family: var(--pk-font-mono, monospace);
  line-height: 1.35;
  white-space: nowrap;
}
.dc__line {
  font-size: clamp(8px, calc(100cqi / 44 / 0.62), 0.85rem);
}
.dc__ch {
  display: inline-block;
  width: 1ch;
  text-align: center;
}
.dc__ch--warn {
  background: rgba(245, 158, 11, 0.28);
}
.dc__ch--bad {
  background: rgba(239, 68, 68, 0.32);
}
.dc__legend {
  font-size: 0.75rem;
}
.dc__checks,
.dc__fixes {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 0 0 6px;
  padding: 0;
  list-style: none;
}
.dc__checks li {
  display: flex;
  align-items: center;
  gap: 6px;
}
.dc__ok {
  color: var(--pk-status-success);
}
.dc__bad {
  color: var(--pk-status-error, #dc2626);
}
.dc__fixes {
  color: var(--pk-text-secondary);
}
.dc__note {
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 0.75rem;
}
</style>
