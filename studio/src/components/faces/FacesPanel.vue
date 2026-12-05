<script setup lang="ts">
// Faces - a faces bundle's whole surface on one page, laid out like the other
// picture workspaces (Reads, Tables, Masks): the galleries listed on the left
// the way their histories are, and the workspace beside them - the live
// camera, a picture, the open gallery's people, RTSP cameras the runner
// watches on its own, a document's machine readable zone, and the add-ons. The camera and the picture are matched
// against the open gallery. Everything goes through the same InsightFace
// Server /v1 API your code calls, relayed by the manager (which holds the
// runner key). The view and the open gallery are the URL's
// (/studio/faces/<view>/<gallery>).
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { storeToRefs } from 'pinia'
import { useModelsStore } from '@/stores/models'
import { useFacesStore } from '@/stores/faces'
import { useToastsStore } from '@/stores/toasts'
import { usePanelFold } from '@/composables/usePanelFold'
import { facesApi, type Collection, type RecognizerStatus } from '@/lib/faces'
import type { ReadSummary } from '@/lib/reads'
import Icon from '@/components/Icon.vue'
import Tooltip from '@/components/ui/Tooltip.vue'
import ToggleGroup from '@/components/ui/ToggleGroup.vue'
import ToggleGroupItem from '@/components/ui/ToggleGroupItem.vue'
import ReadsSidebar from '@/components/reads/ReadsSidebar.vue'
import FacesLive from './FacesLive.vue'
import FacesPicture from './FacesPicture.vue'
import FacesPeople from './FacesPeople.vue'
import FacesCameras from './FacesCameras.vue'
import FacesDocument from './FacesDocument.vue'
import FacesAddons from './FacesAddons.vue'

const models = useModelsStore()
const route = useRoute()
const router = useRouter()
const toasts = useToastsStore()
const faces = useFacesStore()
const { port, collection } = storeToRefs(faces)
const panelOpen = usePanelFold('facesPanelOpen')

let timer: number | undefined
onMounted(() => {
  void models.refresh()
  timer = window.setInterval(() => void models.refresh(), 5000)
})
onUnmounted(() => clearInterval(timer))

// -- the endpoint: the header's picker chooses it (the store); ?port= (the
// model page's "open in Studio") wins once that endpoint is in the list
const endpoints = computed(() => models.models.filter((m) => m.kind === 'faces'))
const wanted = Number(route.query.port) || 0
let wantedTaken = false
watch(
  endpoints,
  (list) => {
    if (wanted && !wantedTaken && list.some((m) => m.port === wanted)) {
      port.value = wanted
      wantedTaken = true
    } else if (list.length && !list.some((m) => m.port === port.value)) {
      port.value = list[0].port ?? 0
    }
  },
  { immediate: true },
)
const api = computed(() => (port.value ? facesApi(port.value) : null))

function fail(title: string, e: unknown): void {
  toasts.push({ tone: 'bad', title, description: e instanceof Error ? e.message : String(e) })
}

// -- the galleries: the list on the left; the open one is what the camera and
// the picture are matched against and what People shows
const collections = ref<Collection[]>([])
const galleriesLoaded = ref(false)
const galleriesError = ref<string | null>(null)
async function loadCollections(): Promise<void> {
  const a = api.value
  if (!a) return
  try {
    const list = await a.collections()
    if (a !== api.value) return
    collections.value = list
    galleriesError.value = null
    galleriesLoaded.value = true
    dropUnknown()
  } catch (e) {
    galleriesError.value = `The galleries were not listed: ${e instanceof Error ? e.message : String(e)}`
  } finally {
    galleriesLoaded.value = true
  }
}
watch(
  api,
  () => {
    collections.value = []
    galleriesLoaded.value = false
    void loadCollections()
  },
  { immediate: true },
)
const gallery = computed(() => collections.value.find((c) => c.id === collection.value) ?? null)

// -- the recognizer serving: a gallery made with another one cannot be
// matched (the runner answers 409) until that one serves again, so the page
// says so and the camera and picture run detect-only
const recognizer = ref<RecognizerStatus | null>(null)
async function loadRecognizer(): Promise<void> {
  const a = api.value
  if (!a) return
  try {
    const r = await a.recognizer()
    if (a === api.value) recognizer.value = r
  } catch {
    // a bundle or runner without the choice: every gallery is its own
    recognizer.value = null
  }
}
watch(
  api,
  () => {
    recognizer.value = null
    void loadRecognizer()
  },
  { immediate: true },
)
const mismatch = computed(() => {
  const g = gallery.value
  const r = recognizer.value
  if (!g || !r || !g.embedding_contract_id || g.embedding_contract_id === r.embedding_contract_id) return null
  const label = (pkg?: string) => r.models.find((m) => m.package_id === pkg)?.label || pkg || 'another recognizer'
  return { made: label(g.model_id), serving: label(r.model_id) }
})
const usableGallery = computed(() => (mismatch.value ? null : gallery.value))
function onRestarted(): void {
  void loadRecognizer()
  void loadCollections()
}
// the sidebar's rows: a gallery and its people, the last changed first
const galleryRows = computed<ReadSummary[]>(() =>
  collections.value
    .map((c) => ({
      id: c.id,
      title: c.name || c.id,
      model: '',
      runs: c.person_count ?? 0,
      createdAt: Date.parse(c.created_at ?? '') || 0,
      updatedAt: Date.parse(c.updated_at ?? '') || 0,
    }))
    .sort((a, b) => b.updatedAt - a.updatedAt),
)

// -- the URL: the list and the view switch navigate, the watcher below
// applies, so a reload, the back button or a pasted link lands on the same
// view and gallery (Masks' rules, Instrument's tabs)
type View = 'live' | 'picture' | 'people' | 'cameras' | 'document' | 'addons'
const VIEWS: View[] = ['live', 'picture', 'people', 'cameras', 'document', 'addons']
function param(raw: unknown): string {
  return typeof raw === 'string' ? raw : ''
}
function go(view: View, gallery: string, replace = false, person = ''): void {
  const params = gallery ? (person ? { view, gallery, person } : { view, gallery }) : { view }
  const to = { name: 'faces', params, query: route.query }
  void (replace ? router.replace(to) : router.push(to))
}
// one person of the open gallery, on People (people/<gallery>/<person>)
const person = computed(() => (tab.value === 'people' ? param(route.params.person) : ''))
const tab = computed<View>({
  get: () => {
    const v = param(route.params.view) as View
    return VIEWS.includes(v) ? v : 'live'
  },
  set: (v) => go(v, collection.value),
})
// a gallery the URL names that this endpoint has not (an old link, or
// another endpoint picked in the header): say so and drop it from the URL
function dropUnknown(): void {
  const g = collection.value
  if (!g || !galleriesLoaded.value || collections.value.some((c) => c.id === g)) return
  toasts.push({ tone: 'bad', title: `No gallery "${g}" on this endpoint` })
  go(tab.value, '', true)
}
let firstRoute = true
watch(
  () => [route.name, route.params.gallery, route.params.view],
  () => {
    // leaving for another page changes the params before this one unmounts
    if (route.name !== 'faces') return
    const g = param(route.params.gallery)
    const initial = firstRoute
    firstRoute = false
    if (g) {
      collection.value = g
      dropUnknown()
    }
    // coming back to the bare page keeps the gallery that was open, and
    // names it; reaching a URL without one from inside the page is "none"
    else if (initial && (collection.value || !route.params.view)) go(tab.value, collection.value, true)
    else collection.value = ''
  },
  { immediate: true },
)

// a new gallery is "Gallery <n>" (renamed from its row's menu), opened on
// People so its first person can be added
async function newGallery(): Promise<void> {
  const a = api.value
  if (!a) return
  const taken = new Set(collections.value.map((c) => c.id))
  let n = collections.value.length + 1
  while (taken.has(`gallery-${n}`)) n++
  try {
    await a.createCollection(`gallery-${n}`, `Gallery ${n}`)
    await loadCollections()
    go('people', `gallery-${n}`)
  } catch (e) {
    fail('The gallery was not made', e)
  }
}
function openGallery(id: string): void {
  if (id !== collection.value) go(tab.value, id)
}
/** No gallery: faces found and described, not named. */
function detectOnly(): void {
  go(tab.value, '')
}
async function renameGallery(id: string, name: string): Promise<void> {
  try {
    await api.value?.renameCollection(id, name)
    await loadCollections()
  } catch (e) {
    fail('The gallery was not renamed', e)
  }
}
async function removeGallery(id: string): Promise<void> {
  try {
    await api.value?.deleteCollection(id)
    if (collection.value === id) go(tab.value, '', true)
    await loadCollections()
  } catch (e) {
    fail('The gallery was not deleted', e)
  }
}
</script>

<template>
  <div class="fx">
    <template v-if="api">
      <ReadsSidebar
        v-if="panelOpen"
        noun="gallery"
        :reads="galleryRows"
        :active-id="collection || null"
        :loaded="galleriesLoaded"
        :error="galleriesError"
        :busy="false"
        @new="newGallery"
        @open="openGallery"
        @rename="renameGallery"
        @remove="removeGallery"
        @fold="panelOpen = false"
      />
      <aside v-else class="fx__rail">
        <Tooltip label="Show galleries" side="right">
          <button class="pk-icon-btn fx__railbtn" type="button" aria-label="Show galleries" @click="panelOpen = true">
            <Icon name="panel-left" :size="18" />
          </button>
        </Tooltip>
        <Tooltip label="New gallery" side="right">
          <button class="pk-icon-btn fx__railbtn" type="button" aria-label="New gallery" @click="newGallery">
            <Icon name="plus" :size="18" />
          </button>
        </Tooltip>
      </aside>
    </template>

    <main class="fx__main">
      <div class="fx__inner">
        <div class="fx__head">
          <div>
            <h1 class="fx__title">Faces</h1>
            <p class="fx__lead">
              Find faces, name them against your galleries and watch cameras - the same InsightFace Server /v1 API
              your code calls.
            </p>
          </div>
        </div>
        <!-- six views: a row of their own under the title, where Masks'
             two-way switch fits beside it -->
        <div v-if="api" class="fx__views">
          <ToggleGroup v-model="tab" label="Faces view" class="fx__seg">
            <ToggleGroupItem value="live" class="fx__segitem"><Icon name="webcam" :size="14" /> Live camera</ToggleGroupItem>
            <ToggleGroupItem value="picture" class="fx__segitem"><Icon name="image" :size="14" /> Picture</ToggleGroupItem>
            <ToggleGroupItem value="people" class="fx__segitem"><Icon name="users" :size="14" /> People</ToggleGroupItem>
            <ToggleGroupItem value="cameras" class="fx__segitem"><Icon name="camera" :size="14" /> RTSP cameras</ToggleGroupItem>
            <ToggleGroupItem value="document" class="fx__segitem"><Icon name="id-card" :size="14" /> Document</ToggleGroupItem>
            <ToggleGroupItem value="addons" class="fx__segitem"><Icon name="sliders" :size="14" /> Add-ons</ToggleGroupItem>
          </ToggleGroup>
        </div>

        <div v-if="!endpoints.length && !models.loading" class="fx__none">
          <Icon name="faces" :size="32" class="fx__none-icon" />
          <p class="fx__none-title">No faces model is running</p>
          <p class="fx__none-txt">Start the Faces bundle in the Manager - it serves this page and the /v1 API.</p>
          <RouterLink class="pk-btn pk-btn--primary" :to="{ name: 'server-new' }">
            <Icon name="play" :size="14" /> Start a model
          </RouterLink>
        </div>

        <template v-else-if="api">
          <p v-if="mismatch && tab !== 'addons' && tab !== 'cameras' && tab !== 'document'" class="fx__mismatch" role="alert">
            <Icon name="alert-triangle" :size="15" />
            <span>
              <strong>{{ gallery?.name || gallery?.id }}</strong> was made with {{ mismatch.made }}; this endpoint
              serves {{ mismatch.serving }}, so its faces cannot be matched. Switch the recognizer back in Add-ons, or
              make a new gallery.
            </span>
          </p>
          <FacesLive v-if="tab === 'live'" :api="api" :gallery="usableGallery" @clear="detectOnly" @changed="loadCollections" />
          <FacesPicture v-else-if="tab === 'picture'" :api="api" :gallery="usableGallery" @clear="detectOnly" />
          <FacesPeople
            v-else-if="tab === 'people'"
            :api="api"
            :gallery="gallery"
            :person="person"
            :locked="!!mismatch"
            @changed="loadCollections"
            @new="newGallery"
            @open="(id: string) => go('people', collection, false, id)"
            @close="go('people', collection)"
          />
          <FacesCameras v-else-if="tab === 'cameras'" :api="api" :gallery="gallery" :collections="collections" />
          <FacesDocument v-else-if="tab === 'document'" :api="api" @addons="go('addons', collection)" />
          <FacesAddons v-else :api="api" :port="port" @restarted="onRestarted" />
        </template>
      </div>
    </main>
  </div>
</template>

<style scoped>
/* the workspace frame, as Reads, Tables and Masks have it */
.fx {
  display: flex;
  width: 100%;
  height: 100%;
  min-height: 0;
  overflow: hidden;
}
.fx__main {
  flex: 1;
  min-width: 0;
  overflow: auto;
  padding: 32px 32px 0;
  container-type: inline-size;
}
.fx__inner {
  max-width: var(--pk-panel-width);
  margin: 0 auto;
  padding-bottom: 32px;
}
/* the history pages' one width rule (variables.css) */
@container (min-width: 1100px) {
  .fx__inner {
    max-width: var(--pk-panel-width-wide);
  }
}
.fx__rail {
  flex: none;
  width: 48px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 12px 0;
  background: var(--pk-bg-surface);
  border-right: 1px solid var(--pk-border-default);
}
.fx__railbtn {
  width: 34px;
  height: 34px;
}
@media (max-width: 800px) {
  .fx :deep(.rsb) {
    width: 210px;
  }
  .fx__main {
    padding: 16px;
  }
}
.fx__head {
  margin-bottom: 14px;
}
.fx__views {
  margin-bottom: 16px;
}
/* the Studio's segmented switch (Reads' and Masks' mode switch) */
.fx__seg {
  display: inline-flex;
  flex-wrap: wrap;
  padding: 2px;
  gap: 2px;
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-inset);
}
.fx__seg :deep(.fx__segitem) {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border: none;
  border-radius: var(--pk-radius-sm);
  background: transparent;
  color: var(--pk-text-muted);
  font: inherit;
  font-size: var(--pk-font-size-sm);
  white-space: nowrap;
  cursor: pointer;
}
.fx__seg :deep(.fx__segitem:hover) {
  color: var(--pk-text-primary);
}
.fx__seg :deep(.fx__segitem[data-state='on']) {
  background: var(--pk-bg-surface);
  color: var(--pk-text-primary);
  box-shadow: 0 0 0 1px var(--pk-border-default);
}
.fx__title {
  font-size: 1.5rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--pk-text-primary);
  margin-bottom: 4px;
}
.fx__lead {
  margin: 0;
  color: var(--pk-text-muted);
  font-size: var(--pk-font-size-sm);
}
.fx__mismatch {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  margin: 0 0 14px;
  padding: 10px 12px;
  border: 1px solid var(--pk-status-warning);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-surface);
  color: var(--pk-text-secondary);
  font-size: var(--pk-font-size-sm);
}
.fx__mismatch > :first-child {
  flex: none;
  margin-top: 2px;
  color: var(--pk-status-warning);
}
.fx__none {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  padding: 64px 24px;
  text-align: center;
}
.fx__none-icon {
  color: var(--pk-text-muted);
}
.fx__none-title {
  margin: 0;
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--pk-text-primary);
}
.fx__none-txt {
  margin: 0 0 6px;
  color: var(--pk-text-muted);
  font-size: var(--pk-font-size-sm);
}
</style>

<style>
/* The pieces every Faces view is built from - Masks' stage and side cards:
   the work on a bordered stage, its controls on cards beside it. Unscoped
   so the views share them, and kept under .fx so they reach nothing else. */
/* two columns down to a narrow window: the stage, and beside it the side
   column (who is in view, the faces found) at a third of the width within
   280-360 px; one column only when the stage would get too small */
.fx .fx-body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) clamp(280px, 32%, 360px);
  gap: 16px;
  align-items: start;
}
@container (max-width: 620px) {
  .fx .fx-body {
    grid-template-columns: minmax(0, 1fr);
  }
}
.fx .fx-stage {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-lg);
  background: var(--pk-bg-surface);
  padding: 16px;
  font-size: var(--pk-font-size-sm);
}
.fx .fx-side {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}
.fx .fx-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-lg);
  background: var(--pk-bg-surface);
  padding: 14px 16px 16px;
  font-size: var(--pk-font-size-sm);
}
.fx .fx-row {
  display: flex;
  align-items: center;
  gap: 10px;
}
.fx .fx-label {
  font-size: var(--pk-font-size-sm);
  font-weight: 600;
  color: var(--pk-text-primary);
}
.fx .fx-row .fx-label {
  margin-right: auto;
}
.fx .fx-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}
.fx .fx-stat {
  margin-left: auto;
  color: var(--pk-text-muted);
  font-size: var(--pk-font-size-sm);
  font-variant-numeric: tabular-nums;
}
.fx .fx-muted {
  margin: 0;
  color: var(--pk-text-muted);
  font-size: var(--pk-font-size-sm);
}
.fx .fx-drop {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  min-height: 320px;
  padding: 24px;
  border: 1px dashed var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
  color: var(--pk-text-muted);
  text-align: center;
}
.fx .fx-drop--click {
  cursor: pointer;
}
.fx .fx-drop--low {
  min-height: 160px;
}
.fx .fx-drop-title {
  margin: 0;
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--pk-text-primary);
}
.fx .fx-list {
  display: flex;
  flex-direction: column;
  list-style: none;
  margin: 0;
  padding: 0;
}
.fx .fx-list > li + li {
  border-top: 1px solid var(--pk-border-default);
}
.fx .fx-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 0;
  border: 0;
  background: none;
  color: var(--pk-accent);
  font: inherit;
  font-size: var(--pk-font-size-sm);
  cursor: pointer;
}
.fx .fx-pics {
  display: flex;
  flex: none;
  gap: 4px;
}
/* a person's gallery picture, beside the face it was matched from */
.fx .fx-ref {
  width: 56px;
  height: 56px;
  flex: none;
  object-fit: cover;
  border-radius: var(--pk-radius-sm);
}
.fx .fx-ref--none {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--pk-bg-inset);
  color: var(--pk-text-secondary);
  font-weight: 600;
}
.fx .fx-pct {
  color: var(--pk-status-success);
  font-variant-numeric: tabular-nums;
}
/* how close the match is, as a bar */
.fx .fx-sim {
  height: 4px;
  border-radius: 2px;
  background: var(--pk-bg-inset);
  overflow: hidden;
}
.fx .fx-sim > span {
  display: block;
  height: 100%;
  background: var(--pk-status-success);
}
.fx .fx-kv {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 2px 10px;
  margin: 0;
}
.fx .fx-kv dt {
  color: var(--pk-text-muted);
}
.fx .fx-kv dd {
  margin: 0;
  color: var(--pk-text-secondary);
}
</style>
