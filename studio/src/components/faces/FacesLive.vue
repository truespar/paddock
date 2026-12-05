<script setup lang="ts">
// The live camera: the webcam streams to the faces endpoint's camera socket
// (useFaceStream) and every answer is drawn over the video - each face's box,
// who it is when the open gallery knows it, and what the add-ons say. The
// view is mirrored, as a self-view is (the marks flip with it, the labels
// still read). A face can be added to the gallery from the frame it was seen
// in. The camera opens when asked (Turn on camera, or Start recognizing),
// never just because the page was opened - as on Masks.
import { computed, nextTick, ref, watch } from 'vue'
import { caption, drawFaces, type Collection, type FacesApi, type LiveFace } from '@/lib/faces'
import { cropFace, useFaceStream } from '@/composables/useFaceStream'
import { usePersonPictures } from '@/composables/usePersonPictures'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import Select from '@/components/ui/Select.vue'
import FacesGallery from './FacesGallery.vue'
import FaceCrop from './FaceCrop.vue'

const props = defineProps<{ api: FacesApi; gallery: Collection | null }>()
const emit = defineEmits<{ changed: []; clear: [] }>()
const toasts = useToastsStore()
const collection = computed(() => props.gallery?.id ?? '')

// The browser gives a page the camera only in a secure context (https, or
// localhost - the Studio on this machine).
const cameraOk = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && window.isSecureContext

const cam = useFaceStream((message) => toasts.push({ tone: 'bad', title: 'The camera stream stopped', description: message }))
const { video, status, statusText, devices, deviceId, running, frame, answered, events, fps } = cam
const overlay = ref<HTMLCanvasElement | null>(null)

// (before the camera is allowed the browser lists cameras without ids)
const deviceOptions = computed(() =>
  devices.value.filter((d) => d.deviceId).map((d, i) => ({ value: d.deviceId, label: d.label || `Camera ${i + 1}` })),
)
const deviceSel = computed<string | number>({
  get: () => deviceId.value,
  set: (v) => void cam.open(String(v)),
})

// The frame keeps the video's own shape at every width, capped by height
// through its width, so the overlay sits on the picture and not on
// letterboxing.
const size = ref<[number, number] | null>(null)
function onMeta(): void {
  const v = video.value
  if (v?.videoWidth && v.videoHeight) size.value = [v.videoWidth, v.videoHeight]
  void nextTick(redraw)
}
const camFit = computed(() => {
  const [w, h] = size.value ?? [16, 9]
  return { aspectRatio: `${w} / ${h}`, maxWidth: `calc(68vh * ${w / h})` }
})

async function toggle(): Promise<void> {
  if (running.value) {
    cam.stop()
    return
  }
  if (status.value !== 'ready') await cam.open(deviceId.value || undefined)
  if (status.value === 'ready') cam.start(props.api.streamUrl(collection.value, 10))
}
// a new gallery choice needs a new session (the socket names it once)
watch(collection, () => {
  if (running.value) cam.start(props.api.streamUrl(collection.value, 10))
})

function redraw(): void {
  const c = overlay.value
  const v = video.value
  const f = frame.value
  if (!c || !v) return
  const w = v.clientWidth
  const h = v.clientHeight
  const dpr = window.devicePixelRatio || 1
  c.width = Math.round(w * dpr)
  c.height = Math.round(h * dpr)
  const g = c.getContext('2d')
  if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)
  if (!f || !running.value) return
  drawFaces(
    g,
    w / f.width,
    f.faces.map((x) => ({
      face: x.face,
      who: x.track.person ?? x.person,
      similarity: x.similarity,
      known: !!(x.track.person ?? x.person),
    })),
    w,
  )
}
watch([frame, running], () => void nextTick(redraw))

const faces = computed<LiveFace[]>(() => (running.value ? (frame.value?.faces ?? []) : []))

// -- each face in view beside the gallery picture it was matched to
const pics = usePersonPictures(() => props.api)
const personOf = (f: LiveFace) => f.track.person ?? f.person ?? null
watch(faces, (list) => {
  for (const f of list) {
    const p = personOf(f)
    if (p) pics.want(collection.value, p.id)
  }
})
function initials(f: LiveFace): string {
  const p = personOf(f)
  return (p?.name || p?.id || '?')
    .split(/\s+/)
    .map((w) => w[0] ?? '')
    .join('')
    .slice(0, 2)
    .toUpperCase()
}

// -- adding a face to the gallery: the face's own crop from the frame it was
// seen in, so the gallery learns that face and not the largest in the frame
const adding = ref<string | null>(null)
const name = ref('')
const busy = ref(false)
function slug(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64)
}
async function add(f: LiveFace): Promise<void> {
  const pic = answered.value
  if (!collection.value || !pic || !name.value.trim()) return
  busy.value = true
  try {
    const blob = await cropFace(pic, f.face.bbox.pixels)
    if (!blob) throw new Error('Could not take the face from the frame.')
    const id = slug(name.value) || `person-${Date.now()}`
    const known = (await props.api.persons(collection.value)).some((p) => p.id === id)
    if (known) await props.api.addFaces(collection.value, id, [blob])
    else await props.api.enroll(collection.value, id, name.value.trim(), [blob])
    toasts.push({ tone: 'good', title: known ? `Another face of ${name.value} added` : `${name.value} added to the gallery` })
    adding.value = null
    name.value = ''
    emit('changed')
    // the socket loaded the gallery's index when it opened: start again so
    // the new face is searched from the next frame
    if (running.value) cam.start(props.api.streamUrl(collection.value, 10))
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'Could not add the face', description: e instanceof Error ? e.message : String(e) })
  } finally {
    busy.value = false
  }
}
/** Another face of someone the gallery already knows - this frame's crop of
 *  them - so they are named more surely in other light and poses. */
async function addKnown(f: LiveFace): Promise<void> {
  const p = personOf(f)
  const pic = answered.value
  if (!collection.value || !p || !pic) return
  busy.value = true
  try {
    const blob = await cropFace(pic, f.face.bbox.pixels)
    if (!blob) throw new Error('Could not take the face from the frame.')
    await props.api.addFaces(collection.value, p.id, [blob])
    toasts.push({ tone: 'good', title: `Another face of ${p.name || p.id} added` })
    emit('changed')
    // the socket loaded the gallery's index when it opened: start again so
    // the new face counts from the next frame
    if (running.value) cam.start(props.api.streamUrl(collection.value, 10))
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'Could not add the face', description: e instanceof Error ? e.message : String(e) })
  } finally {
    busy.value = false
  }
}
function who(f: LiveFace): string {
  const p = f.track.person ?? f.person
  return p?.name || p?.id || (collection.value ? 'Unknown' : 'Face')
}
</script>

<template>
  <div class="fx-body">
    <section class="fx-stage">
      <div v-if="!cameraOk" class="fx-drop">
        <Icon name="webcam-off" :size="32" />
        <p class="fx-drop-title">The camera is not available here</p>
        <p class="fx-muted">The browser offers the camera only over https or on this machine.</p>
      </div>
      <template v-else>
        <div class="lv__cam" :style="camFit">
          <video
            ref="video"
            class="lv__feed"
            autoplay
            muted
            playsinline
            @loadedmetadata="onMeta"
            @resize="onMeta"
          />
          <canvas ref="overlay" class="lv__feed lv__overlay" />
          <div v-if="status !== 'ready'" class="lv__cover">
            <Icon :name="status === 'starting' ? 'webcam' : 'webcam-off'" :size="24" />
            <p>{{ statusText || (status === 'starting' ? 'Turning on the camera...' : 'The camera is off.') }}</p>
            <div v-if="status !== 'starting'" class="lv__retry">
              <Select
                v-if="status === 'failed' && deviceOptions.length > 1"
                v-model="deviceSel"
                placeholder="Choose a camera"
                :options="deviceOptions"
              />
              <button
                class="pk-btn pk-btn--sm"
                :class="{ 'pk-btn--primary': status === 'off' }"
                type="button"
                @click="cam.open(deviceId || undefined)"
              >
                <Icon name="webcam" :size="14" /> {{ status === 'failed' ? 'Try again' : 'Turn on camera' }}
              </button>
            </div>
          </div>
          <span v-if="running" class="lv__pill">
            <span class="lv__dot" />recognizing
            <span v-if="fps" class="lv__rate">{{ fps.toFixed(1) }}/s</span>
          </span>
        </div>
        <div class="fx-bar">
          <button
            class="pk-btn"
            :class="running ? '' : 'pk-btn--primary'"
            type="button"
            :disabled="status === 'starting'"
            @click="toggle"
          >
            <Icon :name="running ? 'stop' : 'play'" :size="14" /> {{ running ? 'Stop' : 'Start recognizing' }}
          </button>
          <template v-if="status === 'ready' && deviceOptions.length > 1">
            <span class="lv__lbl">Camera</span>
            <Select v-model="deviceSel" :options="deviceOptions" />
          </template>
          <span v-if="running && frame" class="fx-stat lv__stat">
            {{ fps.toFixed(1) }} frames/s · {{ frame.processing_ms.toFixed(0) }} ms a frame
          </span>
        </div>
      </template>
    </section>

    <aside class="fx-side">
      <FacesGallery :gallery="gallery" @clear="emit('clear')" />

      <section class="fx-card">
        <div class="fx-row">
          <span class="fx-label">In view</span>
          <span v-if="running" class="fx-muted">{{ faces.length }}</span>
        </div>
        <p v-if="!faces.length" class="fx-muted">
          {{ running ? 'No face in view.' : 'Start recognizing to see faces here.' }}
        </p>
        <ul v-else class="lv__faces">
          <li v-for="f in faces" :key="f.track_id" class="lv__face" :class="{ 'lv__face--known': !!personOf(f) }">
            <div class="fx-pics">
              <FaceCrop :pic="answered" :box="f.face.bbox.pixels" :size="56" />
              <template v-if="personOf(f)">
                <img
                  v-if="pics.picture(collection, personOf(f)!.id)"
                  :src="pics.picture(collection, personOf(f)!.id)!"
                  class="fx-ref"
                  :alt="`${who(f)} in the gallery`"
                />
                <span v-else class="fx-ref fx-ref--none">{{ initials(f) }}</span>
              </template>
            </div>
            <div class="lv__info">
              <div class="lv__who">
                <strong>{{ who(f) }}</strong>
                <span v-if="f.similarity != null" class="fx-pct">{{ (f.similarity * 100).toFixed(0) }}%</span>
              </div>
              <div v-if="personOf(f) && f.similarity != null" class="fx-sim">
                <span :style="{ width: `${Math.max(0, Math.min(1, f.similarity)) * 100}%` }" />
              </div>
              <div class="fx-muted lv__cap">
                {{ caption(f.face).join(' · ') || `quality ${(f.face.quality.score * 100).toFixed(0)}%` }}
              </div>
              <button
                v-if="gallery && personOf(f)"
                class="fx-link"
                type="button"
                :disabled="busy"
                @click="addKnown(f)"
              >
                <Icon name="plus" :size="12" /> Add this face to {{ personOf(f)!.name || personOf(f)!.id }}
              </button>
              <template v-if="gallery && !personOf(f)">
                <div v-if="adding === f.track_id" class="lv__add">
                  <input v-model="name" class="pk-input pk-input--sm" placeholder="Name" @keydown.enter="add(f)" />
                  <button class="pk-btn pk-btn--sm pk-btn--primary" type="button" :disabled="busy || !name.trim()" @click="add(f)">
                    Add
                  </button>
                  <button class="pk-btn pk-btn--sm pk-btn--ghost" type="button" @click="adding = null">Cancel</button>
                </div>
                <button v-else class="fx-link" type="button" @click="adding = f.track_id; name = ''">
                  <Icon name="plus" :size="12" /> Add to {{ gallery.name || gallery.id }}
                </button>
              </template>
            </div>
          </li>
        </ul>
      </section>

      <section class="fx-card">
        <span class="fx-label">Events</span>
        <p v-if="!events.length" class="fx-muted">Tracks entering and leaving show here.</p>
        <ul v-else class="fx-list lv__events">
          <li v-for="(e, i) in events" :key="i">
            <span class="lv__ev">{{ e.type }}</span>
            {{ e.person?.name || e.person?.id || '' }}
          </li>
        </ul>
      </section>
    </aside>
  </div>
</template>

<style scoped>
.lv__cam {
  position: relative;
  width: 100%;
  margin: 0 auto;
  border-radius: var(--pk-radius-md);
  overflow: hidden;
  background: #000;
}
.lv__feed {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
video.lv__feed {
  transform: scaleX(-1);
}
.lv__overlay {
  pointer-events: none;
}
.lv__cover {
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
.lv__cover p {
  max-width: 520px;
  margin: 0;
}
.lv__retry {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 8px;
}
.lv__pill {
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
.lv__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #22c55e;
}
.lv__rate {
  opacity: 0.8;
}
.lv__lbl {
  color: var(--pk-text-secondary);
  white-space: nowrap;
}
.lv__faces {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 56vh;
  overflow: auto;
  list-style: none;
  margin: 0;
  padding: 0;
}
/* a face in view: its crop from the frame, the gallery picture it was
   matched to beside it, and who */
.lv__face {
  display: flex;
  gap: 10px;
  padding: 8px;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
}
.lv__face--known {
  border-left: 3px solid var(--pk-status-success);
}
.lv__info {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.lv__who {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  color: var(--pk-text-primary);
}
.lv__who strong {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.lv__cap {
  overflow: hidden;
  text-overflow: ellipsis;
}
.lv__add {
  display: flex;
  gap: 6px;
  margin-top: 4px;
}
.lv__add .pk-input {
  flex: 1;
  min-width: 0;
}
.lv__events {
  max-height: 260px;
  overflow: auto;
}
.lv__events li {
  padding: 3px 0;
  color: var(--pk-text-secondary);
}
.lv__ev {
  display: inline-block;
  min-width: 92px;
  color: var(--pk-text-muted);
  font-family: var(--pk-font-mono);
  font-size: 0.75rem;
}
</style>
