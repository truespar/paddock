<script setup lang="ts">
// The side card the camera and the picture start with: the gallery their
// faces are matched against - the one open in the galleries list - or none,
// when faces are found and described but not named.
import type { Collection } from '@/lib/faces'
import Icon from '@/components/Icon.vue'

defineProps<{ gallery: Collection | null }>()
const emit = defineEmits<{ clear: [] }>()
</script>

<template>
  <section class="fx-card">
    <div class="fx-row">
      <span class="fx-label">Gallery</span>
      <button v-if="gallery" class="pk-btn pk-btn--sm pk-btn--ghost" type="button" @click="emit('clear')">
        Detect only
      </button>
    </div>
    <p v-if="gallery" class="fg__name">
      <Icon name="users" :size="14" />
      <span class="fg__text">{{ gallery.name || gallery.id }}</span>
      <span class="fx-muted">
        {{ gallery.person_count ?? 0 }} {{ gallery.person_count === 1 ? 'person' : 'people' }}
      </span>
    </p>
    <p v-else class="fx-muted">None - faces are found but not named. Open a gallery in the list to match against it.</p>
  </section>
</template>

<style scoped>
.fg__name {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  color: var(--pk-text-primary);
}
.fg__text {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 500;
}
</style>
