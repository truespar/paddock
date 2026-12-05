<script setup lang="ts">
// The open gallery's people ("persons" in the API) - who the camera and
// pictures are matched against. A person is enrolled from one or more
// pictures (the largest face of each); galleries made here keep their face
// crops, shown as the people's pictures. Galleries themselves are made,
// renamed and deleted in the list beside the page. A person opens on their
// own (people/<gallery>/<person>): every stored picture of them, each one
// removable, and more added.
import { computed, ref, watch } from 'vue'
import type { Collection, FacesApi, Person, StoredFace } from '@/lib/faces'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import Dialog from '@/components/ui/Dialog.vue'
import Tooltip from '@/components/ui/Tooltip.vue'

// locked: the gallery was made with another recognizer - its people show,
// but nothing can be added until that recognizer serves again
const props = defineProps<{ api: FacesApi; gallery: Collection | null; person: string; locked?: boolean }>()
const emit = defineEmits<{ changed: []; new: []; open: [id: string]; close: [] }>()
const toasts = useToastsStore()

function slug(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64)
}
function fail(title: string, e: unknown): void {
  toasts.push({ tone: 'bad', title, description: e instanceof Error ? e.message : String(e) })
}

const people = ref<Person[]>([])
const thumbs = ref<Record<string, string>>({})
const loaded = ref(false)
async function loadPeople(): Promise<void> {
  const g = props.gallery?.id
  people.value = []
  thumbs.value = {}
  loaded.value = false
  if (!g) return
  try {
    const list = await props.api.persons(g)
    if (g !== props.gallery?.id) return
    people.value = list
    for (const p of list) {
      void props.api
        .faces(g, p.id)
        .then((f: StoredFace[]) => {
          if (f[0]) thumbs.value = { ...thumbs.value, [p.id]: props.api.faceImage(g, p.id, f[0].id) }
        })
        .catch(() => {})
    }
  } catch (e) {
    fail('The people were not listed', e)
  } finally {
    loaded.value = true
  }
}
watch(() => props.gallery?.id, () => void loadPeople(), { immediate: true })

const name = ref('')
const files = ref<File[]>([])
const busy = ref(false)
const picker = ref<HTMLInputElement | null>(null)
function onFiles(e: Event): void {
  files.value = [...((e.target as HTMLInputElement).files ?? [])]
}
async function enroll(): Promise<void> {
  const g = props.gallery?.id
  if (!g || !name.value.trim() || !files.value.length) return
  busy.value = true
  try {
    const id = slug(name.value) || `person-${Date.now()}`
    if (people.value.some((p) => p.id === id)) await props.api.addFaces(g, id, files.value)
    else await props.api.enroll(g, id, name.value.trim(), files.value)
    toasts.push({ tone: 'good', title: `${name.value.trim()} added` })
    name.value = ''
    files.value = []
    if (picker.value) picker.value.value = ''
    await loadPeople()
    emit('changed')
  } catch (e) {
    fail('The person was not added', e)
  } finally {
    busy.value = false
  }
}

const pendingRemove = ref<Person | null>(null)
async function confirmRemove(): Promise<void> {
  const p = pendingRemove.value
  const g = props.gallery?.id
  pendingRemove.value = null
  if (!p || !g) return
  try {
    await props.api.deletePerson(g, p.id)
    if (props.person === p.id) emit('close')
    await loadPeople()
    emit('changed')
  } catch (e) {
    fail('The person was not removed', e)
  }
}

// -- one person: every stored picture of them, each removable
const current = computed(() => people.value.find((p) => p.id === props.person) ?? null)
const shots = ref<StoredFace[]>([])
const shotsLoaded = ref(false)
async function loadShots(): Promise<void> {
  const g = props.gallery?.id
  const p = props.person
  shots.value = []
  shotsLoaded.value = false
  if (!g || !p) return
  try {
    const list = await props.api.faces(g, p)
    if (g !== props.gallery?.id || p !== props.person) return
    shots.value = list
  } catch (e) {
    // a person the gallery does not have answers 404: the page says so
    if (!(e instanceof Error && /not.found|404/i.test(e.message))) fail('The pictures were not listed', e)
  } finally {
    shotsLoaded.value = true
  }
}
watch(() => [props.gallery?.id, props.person], () => void loadShots(), { immediate: true })

const pendingShot = ref<StoredFace | null>(null)
async function confirmShot(): Promise<void> {
  const f = pendingShot.value
  const g = props.gallery?.id
  pendingShot.value = null
  if (!f || !g) return
  try {
    await props.api.deleteFace(g, f.person_id, f.id)
    await Promise.all([loadShots(), loadPeople()])
    emit('changed')
  } catch (e) {
    fail('The picture was not removed', e)
  }
}

async function addMore(): Promise<void> {
  const g = props.gallery?.id
  const p = props.person
  if (!g || !p || !files.value.length) return
  busy.value = true
  try {
    await props.api.addFaces(g, p, files.value)
    toasts.push({ tone: 'good', title: `${files.value.length === 1 ? 'A picture' : `${files.value.length} pictures`} of ${current.value?.name || p} added` })
    files.value = []
    if (picker.value) picker.value.value = ''
    await Promise.all([loadShots(), loadPeople()])
    emit('changed')
  } catch (e) {
    fail('The pictures were not added', e)
  } finally {
    busy.value = false
  }
}
function when(iso?: string): string {
  return iso ? new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) : ''
}
</script>

<template>
  <section v-if="!gallery" class="fx-stage">
    <div class="fx-drop">
      <Icon name="users" :size="32" />
      <p class="fx-drop-title">No gallery is open</p>
      <p class="fx-muted">
        Open one in the list, or make a new one - a gallery is who the camera and pictures are matched against.
      </p>
      <button class="pk-btn pk-btn--primary" type="button" @click="emit('new')">
        <Icon name="plus" :size="14" /> New gallery
      </button>
    </div>
  </section>

  <div v-else-if="person" class="fx-body">
    <section class="fx-stage">
      <button class="fx-link pp__back" type="button" @click="emit('close')">
        <Icon name="chevron-left" :size="13" /> All people in {{ gallery.name || gallery.id }}
      </button>
      <div class="fx-row">
        <span class="fx-label pp__title">{{ current?.name || person }}</span>
        <span v-if="shotsLoaded && current" class="fx-muted">
          {{ shots.length }} picture{{ shots.length === 1 ? '' : 's' }} · a match uses the closest
        </span>
      </div>
      <div v-if="shotsLoaded && loaded && !current" class="fx-drop fx-drop--low">
        <p class="fx-muted">No one called "{{ person }}" in this gallery.</p>
      </div>
      <div v-else-if="shotsLoaded && !shots.length" class="fx-drop fx-drop--low">
        <p class="fx-muted">No pictures left - add some beside this, or from the live camera.</p>
      </div>
      <ul v-else class="pp__shots">
        <li v-for="(f, i) in shots" :key="f.id" class="pp__shot">
          <img v-if="f.has_crop !== false" :src="api.faceImage(gallery.id, f.person_id, f.id)" class="pp__img" :alt="`Picture ${i + 1}`" />
          <div v-else class="pp__img pp__thumb--none"><Icon name="faces" :size="22" /></div>
          <div class="fx-muted pp__meta">
            <template v-if="f.quality">quality {{ (f.quality.score * 100).toFixed(0) }}%</template>
            <template v-if="f.created_at"> · {{ when(f.created_at) }}</template>
          </div>
          <Tooltip label="Remove this picture">
            <button class="pk-icon-btn pp__x" type="button" :aria-label="`Remove picture ${i + 1}`" @click="pendingShot = f">
              <Icon name="x" :size="13" />
            </button>
          </Tooltip>
        </li>
      </ul>
    </section>

    <aside v-if="current && !locked" class="fx-side">
      <section class="fx-card">
        <span class="fx-label">Add pictures</span>
        <div class="fx-row">
          <button class="pk-btn" type="button" @click="picker?.click()">
            <Icon name="upload" :size="14" /> Choose pictures
          </button>
          <span class="fx-muted">{{ files.length ? `${files.length} chosen` : 'none chosen' }}</span>
        </div>
        <input ref="picker" type="file" accept="image/*" multiple hidden @change="onFiles" />
        <button class="pk-btn pk-btn--primary" type="button" :disabled="busy || !files.length" @click="addMore">
          <Icon name="plus" :size="14" /> Add to {{ current.name || current.id }}
        </button>
        <p class="fx-muted">
          The largest face of each picture is learned, up to {{ gallery.max_faces_per_person ?? 20 }} a person.
          Pictures in other light and poses make matches surer.
        </p>
      </section>
      <section class="fx-card">
        <span class="fx-label">Remove {{ current.name || current.id }}</span>
        <p class="fx-muted">Takes the person and all their pictures out of the gallery.</p>
        <button class="pk-btn pk-btn--danger" type="button" @click="pendingRemove = current">
          <Icon name="trash" :size="14" /> Remove person
        </button>
      </section>
    </aside>
  </div>

  <div v-else class="fx-body">
    <section class="fx-stage">
      <div class="fx-row">
        <span class="fx-label pp__title">{{ gallery.name || gallery.id }}</span>
        <span class="fx-muted">
          {{ people.length }} {{ people.length === 1 ? 'person' : 'people' }} · a match from
          {{ (gallery.default_threshold * 100).toFixed(0) }}%
        </span>
      </div>
      <div v-if="loaded && !people.length" class="fx-drop fx-drop--low">
        <p class="fx-muted">No one in this gallery yet - add a person beside it, or from the live camera.</p>
      </div>
      <ul v-else class="pp__people">
        <li v-for="p in people" :key="p.id" class="pp__person">
          <button class="pp__open" type="button" :aria-label="`Open ${p.name || p.id}`" @click="emit('open', p.id)">
            <img v-if="thumbs[p.id]" :src="thumbs[p.id]" class="pp__thumb" alt="" />
            <div v-else class="pp__thumb pp__thumb--none"><Icon name="faces" :size="20" /></div>
            <div class="pp__pname">{{ p.name || p.id }}</div>
            <div class="fx-muted">{{ p.face_count }} picture{{ p.face_count === 1 ? '' : 's' }}</div>
          </button>
          <Tooltip label="Remove from the gallery">
            <button class="pk-icon-btn pp__x" type="button" :aria-label="`Remove ${p.name || p.id}`" @click="pendingRemove = p">
              <Icon name="x" :size="13" />
            </button>
          </Tooltip>
        </li>
      </ul>
    </section>

    <aside v-if="!locked" class="fx-side">
      <section class="fx-card">
        <span class="fx-label">Add a person</span>
        <input v-model="name" class="pk-input" placeholder="Person's name" />
        <div class="fx-row">
          <button class="pk-btn" type="button" @click="picker?.click()">
            <Icon name="upload" :size="14" /> Choose pictures
          </button>
          <span class="fx-muted">{{ files.length ? `${files.length} chosen` : 'none chosen' }}</span>
        </div>
        <input ref="picker" type="file" accept="image/*" multiple hidden @change="onFiles" />
        <button
          class="pk-btn pk-btn--primary"
          type="button"
          :disabled="busy || !name.trim() || !files.length"
          @click="enroll"
        >
          <Icon name="plus" :size="14" /> Add person
        </button>
        <p class="fx-muted">
          One or more pictures of the person; the largest face of each is learned. A name already in the gallery
          gets the new pictures added.
        </p>
      </section>
    </aside>
  </div>

  <Dialog
    :open="!!pendingShot"
    role="alertdialog"
    danger
    icon="alert-triangle"
    title="Remove this picture?"
    size="sm"
    @close="pendingShot = null"
  >
    <p class="pp__confirm">
      This picture of <strong>{{ current?.name || person }}</strong> is no longer matched against. Their other
      pictures stay. This can't be undone.
    </p>
    <template #footer>
      <button class="pk-btn pk-btn--ghost" type="button" @click="pendingShot = null">Cancel</button>
      <button class="pk-btn pk-btn--danger" type="button" @click="confirmShot">Remove</button>
    </template>
  </Dialog>

  <Dialog
    :open="!!pendingRemove"
    role="alertdialog"
    danger
    icon="alert-triangle"
    title="Remove this person?"
    size="sm"
    @close="pendingRemove = null"
  >
    <p class="pp__confirm">
      <strong>{{ pendingRemove?.name || pendingRemove?.id }}</strong> and their face pictures will be removed from
      the gallery. This can't be undone.
    </p>
    <template #footer>
      <button class="pk-btn pk-btn--ghost" type="button" @click="pendingRemove = null">Cancel</button>
      <button class="pk-btn pk-btn--danger" type="button" @click="confirmRemove">Remove</button>
    </template>
  </Dialog>
</template>

<style scoped>
.pp__title {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.pp__people {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(128px, 1fr));
  gap: 12px;
  list-style: none;
  margin: 0;
  padding: 0;
}
.pp__person {
  position: relative;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
}
.pp__person:hover {
  border-color: var(--pk-accent);
}
.pp__open {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  width: 100%;
  padding: 10px 8px;
  border: 0;
  border-radius: inherit;
  background: none;
  color: inherit;
  font: inherit;
  cursor: pointer;
}
.pp__back {
  align-self: flex-start;
}
/* one person's pictures: bigger than the people grid's thumbnails */
.pp__shots {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 12px;
  list-style: none;
  margin: 0;
  padding: 0;
}
.pp__shot {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
}
.pp__img {
  width: 100%;
  aspect-ratio: 1;
  object-fit: cover;
  border-radius: var(--pk-radius-sm);
  background: var(--pk-bg-inset);
}
.pp__meta {
  font-size: 0.75rem;
  text-align: center;
}
.pp__thumb {
  width: 96px;
  height: 96px;
  object-fit: cover;
  border-radius: var(--pk-radius-sm);
}
.pp__thumb--none {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--pk-bg-inset);
  color: var(--pk-text-muted);
}
.pp__pname {
  max-width: 100%;
  margin-top: 6px;
  color: var(--pk-text-primary);
  font-weight: 600;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
/* on hover or focus, over the picture's corner on a solid backing */
.pp__x {
  position: absolute;
  top: 4px;
  right: 4px;
  background: var(--pk-bg-surface);
  box-shadow: 0 0 0 1px var(--pk-border-default);
  opacity: 0;
}
.pp__person:hover .pp__x,
.pp__shot:hover .pp__x,
.pp__x:focus-visible {
  opacity: 1;
}
.pp__confirm {
  margin: 0;
  color: var(--pk-text-secondary);
}
</style>
