<script setup lang="ts">
// RTSP cameras the runner watches on its own (InsightFace Server's
// monitors): it pulls the stream, decodes it on the GPU, tracks and names
// the faces against a gallery and keeps the events - nothing goes through
// this page but the list, the state, the events and the live preview.
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import type { Collection, FacesApi, LiveEvent, Monitor, MonitorState } from '@/lib/faces'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import Checkbox from '@/components/ui/Checkbox.vue'
import Dialog from '@/components/ui/Dialog.vue'
import Select from '@/components/ui/Select.vue'
import Tooltip from '@/components/ui/Tooltip.vue'

const props = defineProps<{ api: FacesApi; gallery: Collection | null; collections: Collection[] }>()
const toasts = useToastsStore()

const monitors = ref<Monitor[]>([])
const loaded = ref(false)
const states = ref<Record<string, MonitorState>>({})
const events = ref<Record<string, LiveEvent[]>>({})
const open = ref('')

async function load(): Promise<void> {
  try {
    monitors.value = await props.api.monitors()
    for (const m of monitors.value) {
      void props.api.monitorState(m.id).then((s) => (states.value = { ...states.value, [m.id]: s })).catch(() => {})
    }
    if (open.value) {
      events.value = { ...events.value, [open.value]: await props.api.monitorEvents(open.value) }
    }
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The cameras were not listed', description: e instanceof Error ? e.message : String(e) })
  } finally {
    loaded.value = true
  }
}
let timer: number | undefined
onMounted(() => {
  void load()
  timer = window.setInterval(() => void load(), 3000)
})
onUnmounted(() => clearInterval(timer))

const galleryName = (id: string) => {
  const c = props.collections.find((x) => x.id === id)
  return c?.name || id
}

// -- a new camera: matched against the open gallery unless another is picked
const name = ref('')
const url = ref('')
const choice = ref(props.gallery?.id ?? '')
watch(
  () => props.gallery?.id,
  (id) => {
    if (id && !choice.value) choice.value = id
  },
)
const galleryOptions = computed(() => props.collections.map((c) => ({ value: c.id, label: c.name || c.id })))
const gallerySel = computed<string | number>({
  get: () => choice.value,
  set: (v) => (choice.value = String(v)),
})
const preview = ref(true)
async function add(): Promise<void> {
  if (!name.value.trim() || !url.value.trim() || !choice.value) return
  try {
    const id =
      name.value
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 64) || `camera-${Date.now()}`
    await props.api.createMonitor({ id, name: name.value.trim(), url: url.value.trim(), collection: choice.value, preview: preview.value })
    name.value = ''
    url.value = ''
    open.value = id
    await load()
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The camera was not added', description: e instanceof Error ? e.message : String(e) })
  }
}

const pendingRemove = ref<Monitor | null>(null)
async function confirmRemove(): Promise<void> {
  const m = pendingRemove.value
  pendingRemove.value = null
  if (!m) return
  try {
    await props.api.deleteMonitor(m.id)
    if (open.value === m.id) open.value = ''
    await load()
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The camera was not removed', description: e instanceof Error ? e.message : String(e) })
  }
}
function toggle(m: Monitor): void {
  open.value = open.value === m.id ? '' : m.id
  void load()
}
</script>

<template>
  <div class="fx-body">
    <section class="fx-stage">
      <div v-if="loaded && !monitors.length" class="fx-drop">
        <Icon name="camera" :size="32" />
        <p class="fx-drop-title">No camera is being watched</p>
        <p class="fx-muted">
          Add an RTSP camera beside this - the runner connects to it itself, decodes it on the GPU and names the faces
          against a gallery.
        </p>
      </div>
      <ul v-else class="fx-list">
        <li v-for="m in monitors" :key="m.id" class="cm__item">
          <div class="fx-row">
            <button class="cm__name" type="button" :aria-expanded="open === m.id" @click="toggle(m)">
              <Icon :name="open === m.id ? 'chevron-down' : 'chevron-right'" :size="13" /> {{ m.name || m.id }}
            </button>
            <span class="cm__status" :class="`cm__status--${states[m.id]?.status ?? 'unknown'}`">
              {{ states[m.id]?.status ?? '...' }}
            </span>
            <span class="fx-muted cm__gallery">{{ galleryName(m.collection_id) }}</span>
            <Tooltip label="Stop watching">
              <button class="pk-icon-btn" type="button" :aria-label="`Stop watching ${m.name || m.id}`" @click="pendingRemove = m">
                <Icon name="trash" :size="14" />
              </button>
            </Tooltip>
          </div>
          <p v-if="states[m.id]?.last_error" class="cm__err">{{ states[m.id]?.last_error }}</p>
          <div v-if="open === m.id" class="cm__detail">
            <img v-if="m.preview_enabled" :src="api.preview(m.id)" class="cm__preview" alt="Live preview" />
            <p v-else class="fx-muted">Preview is off for this camera.</p>
            <span class="fx-label">Events</span>
            <ul class="cm__events">
              <li v-for="(e, i) in events[m.id] ?? []" :key="i">
                <span class="cm__ev">{{ e.type }}</span> {{ e.person?.name || e.person?.id || '' }}
              </li>
              <li v-if="!(events[m.id] ?? []).length" class="fx-muted">No events yet.</li>
            </ul>
          </div>
        </li>
      </ul>
    </section>

    <aside class="fx-side">
      <section class="fx-card">
        <span class="fx-label">Watch a camera</span>
        <input v-model="name" class="pk-input" placeholder="Camera name" />
        <input v-model="url" class="pk-input" placeholder="rtsp://user:password@camera/stream" />
        <Select v-model="gallerySel" placeholder="Gallery..." :options="galleryOptions" />
        <label class="cm__check"><Checkbox v-model="preview" /> Live preview</label>
        <button
          class="pk-btn pk-btn--primary"
          type="button"
          :disabled="!name.trim() || !url.trim() || !choice"
          @click="add"
        >
          <Icon name="plus" :size="14" /> Watch
        </button>
        <p class="fx-muted">
          H.264 or H.265 over RTSP, decoded on the GPU. Credentials in the address are kept encrypted on this box.
        </p>
      </section>
    </aside>
  </div>

  <Dialog
    :open="!!pendingRemove"
    role="alertdialog"
    danger
    icon="alert-triangle"
    title="Stop watching this camera?"
    size="sm"
    @close="pendingRemove = null"
  >
    <p class="cm__confirm">
      <strong>{{ pendingRemove?.name || pendingRemove?.id }}</strong> and its events will be removed. The gallery
      stays as it is.
    </p>
    <template #footer>
      <button class="pk-btn pk-btn--ghost" type="button" @click="pendingRemove = null">Cancel</button>
      <button class="pk-btn pk-btn--danger" type="button" @click="confirmRemove">Stop watching</button>
    </template>
  </Dialog>
</template>

<style scoped>
.cm__item {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 0;
}
.cm__item:first-child {
  padding-top: 0;
}
.cm__name {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
  margin-right: auto;
  padding: 0;
  border: 0;
  background: none;
  color: var(--pk-text-primary);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
}
.cm__status {
  color: var(--pk-text-muted);
}
.cm__status--running {
  color: var(--pk-status-success);
}
.cm__status--error {
  color: var(--pk-status-error);
}
.cm__gallery {
  max-width: 180px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.cm__err {
  margin: 0;
  color: var(--pk-status-error);
}
.cm__detail {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.cm__preview {
  display: block;
  width: 100%;
  max-height: 68vh;
  object-fit: contain;
  border-radius: var(--pk-radius-md);
  background: #000;
}
.cm__events {
  max-height: 220px;
  overflow: auto;
  list-style: none;
  margin: 0;
  padding: 0;
}
.cm__events li {
  padding: 3px 0;
  color: var(--pk-text-secondary);
}
.cm__ev {
  display: inline-block;
  min-width: 92px;
  color: var(--pk-text-muted);
  font-family: var(--pk-font-mono);
  font-size: 0.75rem;
}
.cm__check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--pk-text-secondary);
}
.cm__confirm {
  margin: 0;
  color: var(--pk-text-secondary);
}
</style>
