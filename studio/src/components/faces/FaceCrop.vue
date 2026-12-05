<script setup lang="ts">
// One face cut from the picture it was found in - a camera frame or an
// opened picture - as a small square, redrawn whenever the picture or the
// box moves (every answered camera frame). Drawn, never encoded: a frame's
// crops cost a drawImage each.
import { onMounted, ref, watch } from 'vue'
import type { Box } from '@/lib/faces'

const props = withDefaults(defineProps<{ pic: HTMLCanvasElement | null; box: Box; size?: number }>(), { size: 56 })
const c = ref<HTMLCanvasElement | null>(null)

function draw(): void {
  const el = c.value
  const p = props.pic
  if (!el || !p) return
  const dpr = window.devicePixelRatio || 1
  const px = Math.round(props.size * dpr)
  if (el.width !== px) el.width = px
  if (el.height !== px) el.height = px
  const g = el.getContext('2d')
  if (!g) return
  // a square around the box with some of the head and hair, as a gallery
  // crop shows it
  const b = props.box
  const side = Math.max(b.width, b.height) * 1.35
  const sx = b.x + b.width / 2 - side / 2
  const sy = b.y + b.height / 2 - side / 2
  g.fillStyle = '#000'
  g.fillRect(0, 0, px, px)
  g.drawImage(p, sx, sy, side, side, 0, 0, px, px)
}
onMounted(draw)
watch(() => [props.pic, props.box, props.size], draw)
</script>

<template>
  <canvas ref="c" class="fc" :style="{ width: `${size}px`, height: `${size}px` }" />
</template>

<style scoped>
.fc {
  display: block;
  flex: none;
  border-radius: var(--pk-radius-sm);
  background: #000;
}
</style>
