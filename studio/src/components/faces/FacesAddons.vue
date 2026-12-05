<script setup lang="ts">
// The add-ons a faces bundle carries - liveness, learned quality,
// attributes, head pose, gaze, dense landmarks, the face mesh, the MRZ read.
// Each is off until turned on, and a change applies when the endpoint next
// starts (as InsightFace Server's add-ons do): the page says so and can
// restart it.
// Above them, the recognizer the endpoint serves, when the bundle carries a
// choice - the same next-start rule.
import { computed, onMounted, ref } from 'vue'
import { ADDONS, type AddonStatus, type FacesApi, type RecognizerStatus } from '@/lib/faces'
import { useFleetStore } from '@/stores/fleet'
import { useModelsStore } from '@/stores/models'
import { useToastsStore } from '@/stores/toasts'
import Icon from '@/components/Icon.vue'
import Select from '@/components/ui/Select.vue'

const props = defineProps<{ api: FacesApi; port: number }>()
const emit = defineEmits<{ restarted: [] }>()
const toasts = useToastsStore()
const fleet = useFleetStore()
const models = useModelsStore()

const status = ref<Record<string, AddonStatus | null>>({})
/** an add-on's choosable models (the variant add-ons list objects; the
 *  attributes add-on lists its fixed nets by name) */
function variants(key: string): { id: string; model_id: string }[] {
  return (status.value[key]?.models ?? []).filter((m) => typeof m === 'object')
}
const choice = ref<Record<string, string>>({})
async function load(): Promise<void> {
  const out: Record<string, AddonStatus | null> = {}
  await Promise.all(
    ADDONS.map(async (a) => {
      try {
        out[a.key] = await props.api.addon(a.key)
      } catch {
        out[a.key] = null
      }
    }),
  )
  status.value = out
  try {
    rec.value = await props.api.recognizer()
  } catch {
    rec.value = null
  }
  for (const a of ADDONS) {
    const s = out[a.key]
    const v = (s?.models ?? []).filter((m) => typeof m === 'object')
    if (v.length && !choice.value[a.key]) choice.value[a.key] = s?.configured_model ?? v[0].id
  }
}
onMounted(load)

async function set(key: string, on: boolean): Promise<void> {
  try {
    const s = on ? await props.api.enableAddon(key, choice.value[key]) : await props.api.disableAddon(key)
    status.value = { ...status.value, [key]: s }
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The add-on was not changed', description: e instanceof Error ? e.message : String(e) })
  }
}
async function pick(key: string, model: string): Promise<void> {
  choice.value[key] = model
  if (status.value[key]?.configured_enabled) await set(key, true)
}

// -- the recognizer: one serves; a gallery belongs to the one it was made with
const rec = ref<RecognizerStatus | null>(null)
const recOptions = computed(() => (rec.value?.models ?? []).map((m) => ({ value: m.id, label: m.label || m.model_id })))
const recLabel = (id: string) => rec.value?.models.find((m) => m.id === id)?.label || id
async function pickRec(model: string): Promise<void> {
  try {
    rec.value = await props.api.setRecognizer(model)
  } catch (e) {
    toasts.push({ tone: 'bad', title: 'The recognizer was not changed', description: e instanceof Error ? e.message : String(e) })
  }
}

const pending = computed(
  () => ADDONS.some((a) => status.value[a.key]?.restart_required) || !!rec.value?.restart_required,
)
const restarting = ref(false)
async function restart(): Promise<void> {
  restarting.value = true
  try {
    const label = models.models.find((m) => m.port === props.port)?.display ?? `port ${props.port}`
    await fleet.stop(props.port)
    // the endpoint drains first: wait until it is listed as stopped
    for (let i = 0; i < 120 && !fleet.stopped.some((c) => c.port === props.port); i++) {
      await new Promise((r) => setTimeout(r, 500))
      await fleet.refresh()
    }
    await fleet.startConfigured(props.port, label)
    await models.refresh()
    await load()
    emit('restarted')
  } finally {
    restarting.value = false
  }
}

/** Liveness's modes as the row says them. */
const MODES: Record<string, string> = {
  observe: 'observe - scores only, never refuses',
  normal: 'normal - a face that fails is refused',
}
function state(s: AddonStatus | null): string {
  if (!s || !s.installed) return 'not in this bundle'
  const mode = s.mode ? `, ${MODES[s.mode] ?? s.mode}` : ''
  const next =
    s.configured_enabled && s.configured_mode && s.configured_mode !== s.mode
      ? `; ${s.configured_mode} from the next start`
      : ''
  if (s.enabled && s.configured_enabled) return `on${mode}${next}`
  if (s.enabled) return `on until the next start${mode}`
  if (s.configured_enabled) return `on from the next start${next}`
  return 'off'
}
</script>

<template>
  <section class="fx-stage ad">
    <div v-if="pending" class="ad__banner">
      <Icon name="info" :size="14" />
      <span>Changes apply when the endpoint starts again.</span>
      <button class="pk-btn pk-btn--primary" :disabled="restarting" @click="restart">
        <Icon name="regenerate" :size="14" /> {{ restarting ? 'Restarting...' : 'Restart now' }}
      </button>
    </div>
    <ul class="ad__list">
      <li v-if="rec?.installed" class="ad__item">
        <div class="ad__main">
          <div class="ad__name">
            Recognizer
            <span class="ad__state">
              {{ rec.restart_required ? `${recLabel(rec.configured_model)} from the next start` : `${recLabel(rec.active_model)} serving` }}
            </span>
          </div>
          <div class="ad__about">
            Turns each face into the fingerprint galleries are matched by. A gallery belongs to the recognizer it was
            made with: after a switch, galleries made before cannot be matched until it serves again - make new ones.
          </div>
        </div>
        <Select
          :model-value="rec.configured_model"
          :options="recOptions"
          @update:model-value="(v: string | number) => pickRec(String(v))"
        />
      </li>
      <li v-for="a in ADDONS" :key="a.key" class="ad__item">
        <div class="ad__main">
          <div class="ad__name">{{ a.label }} <span class="ad__state">{{ state(status[a.key] ?? null) }}</span></div>
          <div class="ad__about">{{ a.about }}</div>
        </div>
        <template v-if="status[a.key]?.installed">
          <Select
            v-if="variants(a.key).length"
            :model-value="choice[a.key] ?? ''"
            :options="variants(a.key).map((m) => ({ value: m.id, label: m.model_id }))"
            @update:model-value="(v: string | number) => pick(a.key, String(v))"
          />
          <button v-if="status[a.key]?.configured_enabled" class="pk-btn" @click="set(a.key, false)">Turn off</button>
          <button v-else class="pk-btn pk-btn--primary" @click="set(a.key, true)">Turn on</button>
        </template>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.ad__banner {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  border: 1px solid var(--pk-border-default);
  border-radius: var(--pk-radius-md);
  background: var(--pk-bg-base);
  color: var(--pk-text-secondary);
}
.ad__banner .pk-btn {
  margin-left: auto;
}
.ad__list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.ad__item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 0;
}
.ad__item + .ad__item {
  border-top: 1px solid var(--pk-border-default);
}
.ad__item:first-child {
  padding-top: 0;
}
.ad__item:last-child {
  padding-bottom: 0;
}
.ad__main {
  flex: 1;
  min-width: 0;
}
.ad__name {
  color: var(--pk-text-primary);
  font-weight: 600;
}
.ad__state {
  margin-left: 6px;
  color: var(--pk-text-muted);
  font-weight: 400;
}
.ad__about {
  margin-top: 2px;
  color: var(--pk-text-muted);
}
</style>
