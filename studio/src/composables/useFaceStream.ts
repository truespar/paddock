// The Faces page's live camera: the webcam's frames go up the faces
// runner's camera socket (/v1/detect/stream through the manager's relay) as
// JPEGs, one in flight - the next frame is taken when the last one's answer
// arrives, so a slow model never builds up latency - and each answer comes
// back with the frame's faces, their tracks and identities, and the events
// the tracks raise. Paused while the tab is hidden.
import { nextTick, onUnmounted, ref, shallowRef } from 'vue'
import type { FrameMessage, LiveEvent } from '@/lib/faces'

export type CameraStatus = 'off' | 'starting' | 'ready' | 'failed'

/** The long side frames are sent at: the face detector reads 640, so more
 *  only costs upload (a document's zone wants more - its caller says). */
const SEND_SIDE = 960

export function useFaceStream(onError: (message: string) => void, sendSide = SEND_SIDE) {
  const video = ref<HTMLVideoElement | null>(null)
  const status = ref<CameraStatus>('off')
  const statusText = ref('')
  const devices = ref<MediaDeviceInfo[]>([])
  const deviceId = ref('')
  const running = ref(false)
  const frame = shallowRef<FrameMessage | null>(null)
  /** the picture `frame` answers (for crops: enrolling a face) */
  const answered = shallowRef<HTMLCanvasElement | null>(null)
  const events = ref<LiveEvent[]>([])
  const fps = ref(0)
  let stream: MediaStream | null = null
  let ws: WebSocket | null = null
  let sent: HTMLCanvasElement | null = null
  let opening = 0
  let times: number[] = []

  /** Which camera this was, by name, and what to do about one that sends
   *  nothing - choosing another is offered only when there is another. */
  function noPicture(): string {
    const named = devices.value.filter((d) => d.deviceId)
    const which = deviceId.value || (named.length === 1 ? named[0].deviceId : '')
    const label = named.find((d) => d.deviceId === which)?.label
    const cam = label ? `The camera "${label}"` : 'The camera'
    return named.length > 1
      ? `${cam} opened but sent no picture. If another app has it, close it there; if this is not your camera, choose another below. Then try again.`
      : `${cam} opened but sent no picture - another app may be holding it, or it is switched off or covered. Close it there and try again.`
  }

  /** Why the camera did not start, from the browser's error name (the
   *  same reasons the Masks camera gives). Called once the cameras are
   *  listed, so the words can name them. */
  function failed(e: unknown): void {
    const name = e instanceof DOMException ? e.name : ''
    console.warn('camera:', e)
    status.value = 'failed'
    if (name === 'NotFoundError' || name === 'OverconstrainedError') {
      statusText.value = 'No camera was found.'
    } else if (name === 'NotAllowedError' || name === 'SecurityError') {
      statusText.value = 'The camera was not allowed. Allow it for this page in the browser and try again.'
    } else if (name === 'AbortError') {
      // Chromium gives a camera 10 s to send its first frame, then rejects
      // with "Timeout starting video source": the device opened and sent
      // nothing - one held by another app, or a virtual or phone camera the
      // browser picked by default with nothing behind it
      statusText.value = `${noPicture()} (${(e as Error).message})`
    } else if (name === 'NotReadableError') {
      statusText.value = `The camera could not start (${(e as Error).message}) - another app may be holding it. Close it there and try again.`
    } else {
      statusText.value = `The camera could not start: ${e instanceof Error ? e.message : String(e)}`
    }
  }

  /** True once the video shows a frame; false if none comes within `ms`. */
  function firstFrame(el: HTMLVideoElement, ms: number): Promise<boolean> {
    return new Promise((resolve) => {
      const t0 = performance.now()
      const look = () => {
        if (el.videoWidth > 0 && el.readyState >= el.HAVE_CURRENT_DATA) resolve(true)
        else if (performance.now() - t0 > ms) resolve(false)
        else window.setTimeout(look, 100)
      }
      look()
    })
  }

  /** The cameras the browser lists (named once the camera was allowed) -
   *  after a failure too, so another one can be chosen. */
  async function listDevices(): Promise<void> {
    try {
      devices.value = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput')
    } catch {
      devices.value = []
    }
  }

  // A camera can keep its caller waiting with no error: the browser's
  // permission prompt, or a camera another app holds that opens but sends no
  // picture. Each wait says so instead of spinning.
  async function open(id?: string): Promise<void> {
    close()
    const me = ++opening
    status.value = 'starting'
    statusText.value = ''
    if (id) deviceId.value = id
    const slow = window.setTimeout(() => {
      if (me === opening && status.value === 'starting') {
        statusText.value = 'Waiting for the camera - if the browser asks for permission, allow it.'
      }
    }, 2500)
    let s: MediaStream
    try {
      s = await navigator.mediaDevices.getUserMedia({
        video: id ? { deviceId: { exact: id } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
    } catch (e) {
      // A camera that cannot start at 1280 x 720 may still start in its own
      // format: one more try with no size asked, then the reason
      const name = e instanceof DOMException ? e.name : ''
      const retry = !id && (name === 'AbortError' || name === 'NotReadableError' || name === 'OverconstrainedError')
      let again: MediaStream | null = null
      let last = e
      if (retry && me === opening) {
        statusText.value = 'The camera did not start at 1280 x 720 - trying its own format...'
        try {
          again = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        } catch (e2) {
          last = e2
        }
      }
      if (!again) {
        window.clearTimeout(slow)
        if (me === opening) {
          await listDevices()
          if (me === opening) failed(last)
        }
        return
      }
      s = again
    }
    window.clearTimeout(slow)
    if (me !== opening) {
      for (const t of s.getTracks()) t.stop()
      return
    }
    stream = s
    statusText.value = ''
    await nextTick()
    const el = video.value
    if (!el || me !== opening) {
      if (me === opening) close()
      return
    }
    el.srcObject = s
    // autoplay starts it; play() is only a nudge and is never waited on - a
    // stream with no frames leaves its promise pending forever
    el.play().catch(() => {})
    const ok = await firstFrame(el, 8000)
    if (me !== opening) return
    if (!ok) {
      close()
      await listDevices()
      status.value = 'failed'
      statusText.value = noPicture()
      return
    }
    await listDevices()
    if (me !== opening) return
    deviceId.value = s.getVideoTracks()[0]?.getSettings().deviceId ?? id ?? ''
    status.value = 'ready'
  }

  /** The current frame at `sendSide` on its long side (never up). */
  function grab(): HTMLCanvasElement | null {
    const el = video.value
    if (!el || !el.videoWidth || !el.videoHeight) return null
    const k = Math.min(1, sendSide / Math.max(el.videoWidth, el.videoHeight))
    const c = document.createElement('canvas')
    c.width = Math.max(1, Math.round(el.videoWidth * k))
    c.height = Math.max(1, Math.round(el.videoHeight * k))
    c.getContext('2d')?.drawImage(el, 0, 0, c.width, c.height)
    return c
  }

  function pump(): void {
    if (!ws || ws.readyState !== WebSocket.OPEN || !running.value) return
    if (document.hidden) {
      window.setTimeout(pump, 250)
      return
    }
    const c = grab()
    if (!c) {
      window.setTimeout(pump, 100)
      return
    }
    sent = c
    c.toBlob(
      (b) => {
        if (b && ws && ws.readyState === WebSocket.OPEN) ws.send(b)
        else window.setTimeout(pump, 100)
      },
      'image/jpeg',
      0.85,
    )
  }

  /** Opens a session on `url` and streams until stop(). */
  function start(url: string): void {
    stop()
    events.value = []
    frame.value = null
    times = []
    const sock = new WebSocket(url)
    ws = sock
    running.value = true
    sock.onmessage = (ev: MessageEvent<string>) => {
      let msg: { type?: string; [k: string]: unknown }
      try {
        msg = JSON.parse(ev.data)
      } catch {
        return
      }
      if (msg.type === 'session.created') pump()
      else if (msg.type === 'frame') {
        frame.value = msg as unknown as FrameMessage
        answered.value = sent
        // answers a second over the last two seconds' span (not the window:
        // a half-full window right after the start read as half the rate)
        const now = performance.now()
        times = [...times.filter((t) => now - t < 2000), now]
        const span = (times[times.length - 1] - times[0]) / 1000
        fps.value = span > 0 ? (times.length - 1) / span : 0
        const ev2 = (msg as unknown as FrameMessage).events
        if (ev2?.length) events.value = [...ev2.slice().reverse(), ...events.value].slice(0, 50)
        pump()
      } else if (msg.type === 'events') {
        const list = (msg.events as LiveEvent[] | undefined) ?? []
        if (list.length) events.value = [...list.slice().reverse(), ...events.value].slice(0, 50)
      } else if (msg.type === 'error') {
        const e = msg.error as { message?: string } | undefined
        onError(e?.message ?? 'The faces endpoint reported an error.')
        if (msg.fatal) stop()
      }
    }
    sock.onclose = () => {
      if (ws === sock) {
        ws = null
        running.value = false
      }
    }
    sock.onerror = () => {
      if (ws === sock) onError('The faces endpoint could not be reached.')
    }
  }

  function stop(): void {
    const sock = ws
    ws = null
    running.value = false
    if (sock) {
      if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ type: 'finish' }))
      window.setTimeout(() => sock.close(), 500)
    }
  }

  function close(): void {
    opening++
    stop()
    for (const t of stream?.getTracks() ?? []) t.stop()
    stream = null
    if (video.value) video.value.srcObject = null
    status.value = 'off'
  }

  onUnmounted(close)
  return { video, status, statusText, devices, deviceId, running, frame, answered, events, fps, open, close, start, stop }
}

/** A face's crop from `pic` with `margin` of its box around it, as a JPEG -
 *  what enrolling a face from a frame sends, so the gallery gets that face
 *  and not the largest one in the frame. */
export function cropFace(
  pic: HTMLCanvasElement,
  box: { x: number; y: number; width: number; height: number },
  margin = 0.6,
): Promise<Blob | null> {
  const mx = box.width * margin
  const my = box.height * margin
  const x0 = Math.max(0, Math.floor(box.x - mx))
  const y0 = Math.max(0, Math.floor(box.y - my))
  const x1 = Math.min(pic.width, Math.ceil(box.x + box.width + mx))
  const y1 = Math.min(pic.height, Math.ceil(box.y + box.height + my))
  const c = document.createElement('canvas')
  c.width = Math.max(1, x1 - x0)
  c.height = Math.max(1, y1 - y0)
  c.getContext('2d')?.drawImage(pic, x0, y0, c.width, c.height, 0, 0, c.width, c.height)
  return new Promise((resolve) => c.toBlob((b) => resolve(b), 'image/jpeg', 0.92))
}
