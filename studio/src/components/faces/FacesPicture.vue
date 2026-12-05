<script setup lang="ts">
// A picture: every face the endpoint finds, drawn over it with what the
// enabled add-ons say (POST /v1/detect), and - with a gallery open - who
// each face is (POST /v1/collections/<id>/search on the face's own crop),
// asked for every face as soon as the picture is read. Each face's card
// shows its crop beside the gallery picture it was matched to.
import { nextTick, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { drawFaces, type Collection, type FaceResult, type FacesApi, type SearchMatch } from '@/lib/faces'
import { cropFace } from '@/composables/useFaceStream'
import { usePersonPictures } from '@/composables/usePersonPictures'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import FacesGallery from './FacesGallery.vue'
import FaceCrop from './FaceCrop.vue'

const props = defineProps<{ api: FacesApi; gallery: Collection | null }>()
const emit = defineEmits<{ clear: [] }>()
const toasts = useToastsStore()

const pic = shallowRef<HTMLCanvasElement | null>(null)
const frame = ref<HTMLDivElement | null>(null)
const view = ref<HTMLCanvasElement | null>(null)
const faces = ref<FaceResult[]>([])
const matches = ref<Record<number, SearchMatch[] | 'none'>>({})
const busy = ref(false)
const file = ref<HTMLInputElement | null>(null)

async function load(blob: Blob): Promise<void> {
  round++
  busy.value = true
  faces.value = []
  matches.value = {}
  try {
    const bmp = await createImageBitmap(blob)
    const c = document.createElement('canvas')
    c.width = bmp.width
    c.height = bmp.height
    c.getContext('2d')?.drawImage(bmp, 0, 0)
    pic.value = c
    faces.value = (await props.api.detect(blob)).faces
    await nextTick()
    draw()
    void identify()
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The picture was not read', description: e instanceof Error ? e.message : String(e) })
  } finally {
    busy.value = false
  }
}

/** The picture at the stage's width (never up), and never taller than most
 *  of the window. */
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
  drawFaces(
    g,
    k,
    faces.value.map((f, i) => {
      const m = matches.value[i]
      const best = Array.isArray(m) ? m[0] : undefined
      return { face: f, who: best?.person, similarity: best?.similarity, known: !!best }
    }),
  )
}
// the stage changes width with the window and the galleries list
let seen: ResizeObserver | null = null
onMounted(() => {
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
// another gallery: the names found were the last one's - ask this one
watch(
  () => props.gallery?.id,
  () => {
    matches.value = {}
    draw()
    void identify()
  },
)

const pics = usePersonPictures(() => props.api)
// every identify bumps this: a newer picture or gallery wins over a slower
// earlier round
let round = 0
/** Who every face is, one search at a time, each card filling in as its
 *  answer comes. */
async function identify(): Promise<void> {
  const me = ++round
  const p = pic.value
  const g = props.gallery
  if (!p || !g) return
  for (let i = 0; i < faces.value.length; i++) {
    try {
      const crop = await cropFace(p, faces.value[i].bbox.pixels)
      if (!crop) continue
      const r = await props.api.search(g.id, crop, 3)
      if (me !== round) return
      matches.value = { ...matches.value, [i]: r.matches.length ? r.matches : 'none' }
      if (r.matches[0]) pics.want(g.id, r.matches[0].person.id)
      draw()
    } catch (e) {
      if (me !== round) return
      toasts.push({ tone: 'bad', title: 'The search failed', description: e instanceof Error ? e.message : String(e) })
      return
    }
  }
}
function best(i: number): SearchMatch | null {
  const m = matches.value[i]
  return Array.isArray(m) ? (m[0] ?? null) : null
}
function others(i: number): SearchMatch[] {
  const m = matches.value[i]
  return Array.isArray(m) ? m.slice(1) : []
}
function initials(name: string): string {
  return name
    .split(/\s+/)
    .map((w) => w[0] ?? '')
    .join('')
    .slice(0, 2)
    .toUpperCase()
}

function onFile(e: Event): void {
  const f = (e.target as HTMLInputElement).files?.[0]
  if (f) void load(f)
}
function onDrop(e: DragEvent): void {
  const f = e.dataTransfer?.files?.[0]
  if (f) void load(f)
}
function onPaste(e: ClipboardEvent): void {
  const item = [...(e.clipboardData?.items ?? [])].find((x) => x.type.startsWith('image/'))
  const f = item?.getAsFile()
  if (f) void load(f)
}

function pct(v?: number): string {
  return v == null ? '-' : `${(v * 100).toFixed(0)}%`
}
function deg(v?: number): string {
  return v == null ? '-' : `${v.toFixed(1)}°`
}
</script>

<template>
  <div class="fx-body" @dragover.prevent @drop.prevent="onDrop">
    <section class="fx-stage">
      <div ref="frame" class="pc__frame">
        <div v-if="!pic" class="fx-drop fx-drop--click" @click="file?.click()">
          <Icon name="upload" :size="32" />
          <p class="fx-drop-title">Drop a picture here</p>
          <p class="fx-muted">Or paste one, or click to choose a file - every face in it is found.</p>
        </div>
        <canvas v-show="pic" ref="view" class="pc__view" />
      </div>
      <div class="fx-bar">
        <button class="pk-btn" type="button" @click="file?.click()">
          <Icon name="upload" :size="14" /> {{ pic ? 'Another picture' : 'Choose a picture' }}
        </button>
        <span v-if="busy" class="fx-stat">Reading...</span>
        <span v-else-if="pic" class="fx-stat">{{ faces.length }} face{{ faces.length === 1 ? '' : 's' }}</span>
        <input ref="file" type="file" accept="image/*" hidden @change="onFile" />
      </div>
    </section>

    <aside class="fx-side">
      <FacesGallery :gallery="gallery" @clear="emit('clear')" />
      <section v-if="pic && !busy && !faces.length" class="fx-card">
        <p class="fx-muted">No face was found in this picture.</p>
      </section>
      <section v-for="(f, i) in faces" :key="i" class="fx-card pc__face" :class="{ 'pc__face--known': !!best(i) }">
        <div class="pc__top">
          <div class="fx-pics">
            <FaceCrop :pic="pic" :box="f.bbox.pixels" :size="56" />
            <template v-if="gallery && best(i)">
              <img
                v-if="pics.picture(gallery.id, best(i)!.person.id)"
                :src="pics.picture(gallery.id, best(i)!.person.id)!"
                class="fx-ref"
                :alt="`${best(i)!.person.name || best(i)!.person.id} in the gallery`"
              />
              <span v-else class="fx-ref fx-ref--none">{{ initials(best(i)!.person.name || best(i)!.person.id) }}</span>
            </template>
          </div>
          <div class="pc__info">
            <div class="pc__who">
              <strong>{{ best(i) ? best(i)!.person.name || best(i)!.person.id : `Face ${i + 1}` }}</strong>
              <span v-if="best(i)" class="fx-pct">{{ (best(i)!.similarity * 100).toFixed(0) }}%</span>
            </div>
            <div v-if="best(i)" class="fx-sim">
              <span :style="{ width: `${Math.max(0, Math.min(1, best(i)!.similarity)) * 100}%` }" />
            </div>
            <span v-if="gallery && matches[i] === undefined" class="fx-muted">Searching the gallery...</span>
            <span v-else-if="matches[i] === 'none'" class="fx-muted">Not in the gallery</span>
            <span v-else-if="others(i).length" class="fx-muted">
              also {{ others(i).map((m) => `${m.person.name || m.person.id} ${(m.similarity * 100).toFixed(0)}%`).join(', ') }}
            </span>
          </div>
        </div>
        <dl class="fx-kv pc__kv">
          <dt>Detection</dt><dd>{{ pct(f.detection_score) }}</dd>
          <dt>Quality</dt>
          <dd>
            {{ pct(f.quality.score) }}<template v-if="f.quality.fiqa != null"> · learned {{ f.quality.fiqa.toFixed(2) }}</template>
          </dd>
          <template v-if="f.liveness">
            <dt>Liveness</dt><dd>{{ f.liveness.is_live ? 'live' : 'not live' }} ({{ pct(f.liveness.live_score) }})</dd>
          </template>
          <template v-if="f.attributes?.gender">
            <dt>Gender</dt><dd>{{ f.attributes.gender }} ({{ pct(f.attributes.gender_probability) }})</dd>
          </template>
          <template v-if="f.attributes?.age_group">
            <dt>Age group</dt><dd>{{ f.attributes.age_group }} ({{ pct(f.attributes.age_group_probability) }})</dd>
          </template>
          <template v-if="f.attributes?.left_eye_open != null">
            <dt>Eyes open</dt><dd>left {{ pct(f.attributes.left_eye_open) }}, right {{ pct(f.attributes.right_eye_open) }}</dd>
            <dt>Eyeglasses</dt><dd>{{ pct(f.attributes.eyeglasses) }}</dd>
            <dt>Sunglasses</dt><dd>{{ pct(f.attributes.sunglasses) }}</dd>
            <dt>Mask</dt><dd>{{ pct(f.attributes.mask) }}</dd>
          </template>
          <template v-if="f.head_pose">
            <dt>Head pose</dt>
            <dd>yaw {{ deg(f.head_pose.yaw) }}, pitch {{ deg(f.head_pose.pitch) }}, roll {{ deg(f.head_pose.roll) }}</dd>
          </template>
          <template v-if="f.gaze"><dt>Gaze</dt><dd>yaw {{ deg(f.gaze.yaw) }}, pitch {{ deg(f.gaze.pitch) }}</dd></template>
          <template v-if="f.dense_landmarks">
            <dt>Landmarks</dt><dd>{{ f.dense_landmarks.points.length }} points ({{ f.dense_landmarks.scheme }})</dd>
          </template>
          <template v-if="f.mesh"><dt>Mesh</dt><dd>{{ f.mesh.points.length }} points</dd></template>
        </dl>
      </section>
    </aside>
  </div>
</template>

<style scoped>
.pc__frame {
  width: 100%;
}
.pc__view {
  display: block;
  margin: 0 auto;
  border-radius: var(--pk-radius-md);
}
.pc__face--known {
  border-left: 3px solid var(--pk-status-success);
}
.pc__top {
  display: flex;
  gap: 10px;
}
.pc__info {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.pc__who {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  color: var(--pk-text-primary);
}
.pc__who strong {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
