// The Faces page's API: InsightFace Server's /v1 surface on a faces runner,
// reached through the manager's relay (/api/runners/<port>/faces/...), which
// holds the runner key - the browser never opens a runner port. Types cover
// the fields the page reads; the runner answers with more.

export interface Box {
  x: number
  y: number
  width: number
  height: number
}

export interface FaceResult {
  bbox: { pixels: Box }
  landmarks: [number, number][]
  detection_score: number
  quality: { score: number; sharpness: number; brightness: number; pose: number; fiqa?: number }
  liveness?: { status: string; is_live: boolean; live_score: number }
  attributes?: {
    gender?: string
    gender_probability?: number
    age_group?: string
    age_group_probability?: number
    left_eye_open?: number
    right_eye_open?: number
    eyeglasses?: number
    sunglasses?: number
    mask?: number
  }
  head_pose?: { pitch: number; yaw: number; roll: number }
  gaze?: { pitch: number; yaw: number }
  dense_landmarks?: { scheme: string; points: [number, number][] }
  mesh?: { presence: number; points: [number, number, number][] }
}

export interface PersonRef {
  id: string
  name: string | null
  external_id?: string | null
}

/** One face of a camera frame: its result, this frame's match and the
 *  track's settled identity. */
export interface LiveFace {
  status: string
  face: FaceResult
  person?: PersonRef | null
  similarity?: number | null
  track_id: string
  track: { status: string; person?: PersonRef | null; confirmed: boolean }
}

export interface LiveEvent {
  type: string
  track_id?: string
  person?: PersonRef | null
  similarity?: number | null
  [k: string]: unknown
}

export interface FrameMessage {
  type: 'frame'
  frame: number
  received: number
  processed: number
  dropped: number
  width: number
  height: number
  faces: LiveFace[]
  matched_faces: number
  unknown_faces: number
  events: LiveEvent[]
  processing_ms: number
  latency_ms: number
  /** the zone, on the frames it was read on (the socket's `mrz` option) */
  mrz?: MrzResult
}

/** A correction the zone's check digits (or format) allowed. */
export interface MrzCorrection {
  line: number
  position: number
  read: string
  used: string
  reason: string
}

/** A document's machine readable zone (POST /v1/mrz). */
export interface MrzResult {
  found: boolean
  format: 'TD1' | 'TD2' | 'TD3' | null
  /** as read, before any correction */
  lines: string[]
  /** each character's probability */
  confidence: number[][]
  /** the zone's corners in picture pixels, upright from its top-left */
  region: [number, number][] | null
  /** degrees clockwise the picture was turned to read it */
  rotation: number | null
  check_digits: Record<string, boolean | null> | null
  valid: boolean
  corrected: MrzCorrection[]
  fields: Record<string, string> | null
  processing_ms?: number
}

export interface Collection {
  id: string
  name: string
  description: string
  default_threshold: number
  max_faces_per_person?: number
  /** the recognizer the gallery was made with (its package) and the
   *  embedding space - matched only while that recognizer serves */
  model_id?: string
  embedding_contract_id?: string
  person_count?: number
  face_count?: number
  created_at?: string
  updated_at?: string
}

export interface Person {
  id: string
  name: string | null
  external_id: string | null
  face_count: number
  created_at: string
}

export interface StoredFace {
  id: string
  person_id: string
  has_crop?: boolean
  quality?: { score: number }
  detection_score?: number
  created_at?: string
}

export interface SearchMatch {
  person: Person
  similarity: number
  matched_face_id: string
}

export interface Monitor {
  id: string
  name: string
  description: string
  enabled: boolean
  source: { type: string; url?: string }
  collection_id: string
  preview_enabled: boolean
  inference_fps: number
}

export interface MonitorState {
  status?: string
  connected?: boolean
  last_frame_at?: string | null
  last_error?: string | null
  reconnects?: number
  [k: string]: unknown
}

export interface AddonStatus {
  enabled: boolean
  installed: boolean
  configured_enabled: boolean
  restart_required: boolean
  active_model?: string | null
  configured_model?: string | null
  models?: { id: string; model_id: string }[]
  /** liveness: the mode in force (normal refuses, observe reports) and the
   *  one the next start applies */
  mode?: string | null
  configured_mode?: string | null
}

/** The recognizers a bundle carries and the one serving
 *  (GET /v1/addons/recognizer). */
export interface RecognizerStatus {
  installed: boolean
  active_model: string
  configured_model: string
  default_model: string
  restart_required: boolean
  model_id: string
  embedding_contract_id: string
  models: { id: string; model_id: string; label?: string | null; kind: string; package_id?: string | null }[]
}

/** The add-ons a bundle may carry, in the order the page lists them. */
export const ADDONS: { key: string; label: string; about: string }[] = [
  { key: 'liveness', label: 'Liveness', about: 'Anti-spoofing: is this a live face or a photo of one. In normal mode a face that fails is not identified.' },
  { key: 'quality', label: 'Learned quality', about: 'How useful a face is for recognition (eDifFIQA), beside the basic sharpness, brightness and pose.' },
  { key: 'attributes', label: 'Attributes', about: 'Age group and gender (race is never inferred), eyes open, eyeglasses, sunglasses, mask.' },
  { key: 'head_pose', label: 'Head pose', about: 'Pitch, yaw and roll of the head in degrees.' },
  { key: 'gaze', label: 'Gaze', about: 'Where the eyes look: pitch and yaw in degrees.' },
  { key: 'landmarks', label: 'Dense landmarks', about: '98 or 68 points around the brows, eyes, nose, mouth and jaw.' },
  { key: 'mesh', label: 'Face mesh', about: 'A 3D mesh of 468 points, or 478 with the irises.' },
  { key: 'mrz', label: 'MRZ read', about: "A passport's or ID card's machine readable zone from a photo or the camera, with check digits and fields." },
]

/** An error the runner (or the relay) answered with, as one line. */
export async function errorOf(r: Response): Promise<string> {
  try {
    const body = (await r.json()) as { error?: { message?: string } | string }
    const e = body.error
    if (typeof e === 'string') return e
    if (e?.message) return e.message
  } catch {
    /* not JSON */
  }
  return `${r.status} ${r.statusText}`
}

/** The page's client for one faces endpoint. */
export function facesApi(port: number) {
  const base = `/api/runners/${port}/faces`
  async function json<T>(path: string, init?: RequestInit): Promise<T> {
    const r = await fetch(`${base}/${path}`, init)
    if (!r.ok) throw new Error(await errorOf(r))
    // a delete answers 204 with no body: done, nothing to read
    const text = r.status === 204 ? '' : await r.text()
    return (text ? JSON.parse(text) : undefined) as T
  }
  const post = <T>(path: string, body: unknown) =>
    json<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const form = <T>(path: string, f: FormData) => json<T>(path, { method: 'POST', body: f })
  const enc = encodeURIComponent
  return {
    base,
    system: () => json<Record<string, unknown>>('system'),
    /** The document's machine readable zone (the `mrz` add-on). */
    mrz(image: Blob): Promise<MrzResult> {
      const f = new FormData()
      f.append('image', image, 'document.jpg')
      return form('mrz', f)
    },
    detect(image: Blob, maxFaces = 50): Promise<{ faces: FaceResult[] }> {
      const f = new FormData()
      f.append('image', image, 'picture.jpg')
      f.append('max_faces', String(maxFaces))
      return form('detect', f)
    },
    search(collection: string, image: Blob, limit = 5): Promise<{ matches: SearchMatch[]; searched_face: FaceResult }> {
      const f = new FormData()
      f.append('image', image, 'picture.jpg')
      f.append('limit', String(limit))
      return form(`collections/${enc(collection)}/search`, f)
    },
    collections: () => json<{ collections: Collection[] }>('collections').then((b) => b.collections),
    // galleries made here keep their face crops, so the People tab can show them
    createCollection: (id: string, name: string) =>
      post<{ collection: Collection }>('collections', { id, name, save_face_crops: true }),
    renameCollection: (id: string, name: string) =>
      json<{ collection: Collection }>(`collections/${enc(id)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name }),
      }),
    deleteCollection: (id: string) =>
      json<unknown>(`collections/${enc(id)}?force=true`, { method: 'DELETE' }),
    persons: (c: string) => json<{ persons: Person[] }>(`collections/${enc(c)}/persons`).then((b) => b.persons),
    /** Enroll a new person from one or more pictures (the largest face of each). */
    enroll(c: string, id: string, name: string, images: Blob[]): Promise<{ person: Person }> {
      const f = new FormData()
      f.append('id', id)
      if (name) f.append('name', name)
      f.append('review_mode', 'off')
      f.append('embedding_mode', 'server')
      images.forEach((b, i) => f.append('images', b, `face-${i}.jpg`))
      return form(`collections/${enc(c)}/persons`, f)
    },
    addFaces(c: string, person: string, images: Blob[]): Promise<unknown> {
      const f = new FormData()
      f.append('review_mode', 'off')
      f.append('embedding_mode', 'server')
      images.forEach((b, i) => f.append('images', b, `face-${i}.jpg`))
      return form(`collections/${enc(c)}/persons/${enc(person)}/faces`, f)
    },
    deletePerson: (c: string, p: string) =>
      json<unknown>(`collections/${enc(c)}/persons/${enc(p)}`, { method: 'DELETE' }),
    faces: (c: string, p: string) =>
      json<{ faces: StoredFace[] }>(`collections/${enc(c)}/persons/${enc(p)}/faces`).then((b) => b.faces),
    deleteFace: (c: string, p: string, f: string) =>
      json<unknown>(`collections/${enc(c)}/persons/${enc(p)}/faces/${enc(f)}`, { method: 'DELETE' }),
    faceImage: (c: string, p: string, f: string) =>
      `${base}/collections/${enc(c)}/persons/${enc(p)}/faces/${enc(f)}/image`,
    monitors: () => json<{ monitors: Monitor[] }>('monitors').then((b) => b.monitors),
    createMonitor: (m: { id: string; name: string; url: string; collection: string; preview: boolean }) =>
      post<unknown>('monitors', {
        id: m.id,
        name: m.name,
        enabled: true,
        source: { type: 'rtsp', url: m.url },
        collection_id: m.collection,
        preview_enabled: m.preview,
      }),
    deleteMonitor: (id: string) => json<unknown>(`monitors/${enc(id)}`, { method: 'DELETE' }),
    monitorState: (id: string) =>
      json<{ state: MonitorState }>(`monitors/${enc(id)}/state`).then((b) => b.state),
    monitorEvents: (id: string) =>
      json<{ events: LiveEvent[] }>(`monitors/${enc(id)}/events?limit=20`).then((b) => b.events),
    preview: (id: string) => `${base}/monitors/${enc(id)}/preview.mjpeg`,
    addon: (key: string) => json<AddonStatus>(`addons/${key}`),
    enableAddon: (key: string, model?: string) => post<AddonStatus>(`addons/${key}/enable`, model ? { model } : {}),
    disableAddon: (key: string) => post<AddonStatus>(`addons/${key}/disable`, {}),
    recognizer: () => json<RecognizerStatus>('addons/recognizer'),
    /** Serve this recognizer from the next start. */
    setRecognizer: (model: string) => post<RecognizerStatus>('addons/recognizer/enable', { model }),
    /** The camera socket's URL (ws or wss as the page is served); `mrzFps`
     *  reads the document's zone too, that often a second. */
    streamUrl(collection: string, maxFps: number, mrzFps?: number): string {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const q = new URLSearchParams({ max_fps: String(maxFps), max_faces: '20' })
      if (collection) q.set('collection_id', collection)
      if (mrzFps) {
        q.set('mrz', 'true')
        q.set('mrz_fps', String(mrzFps))
      }
      return `${proto}//${location.host}${base}/detect/stream?${q}`
    },
  }
}

export type FacesApi = ReturnType<typeof facesApi>

/** A face's caption: who (when known) and the add-ons' headlines. */
export function caption(f: FaceResult, who?: PersonRef | null, similarity?: number | null): string[] {
  const out: string[] = []
  if (who) out.push(`${who.name || who.id}${similarity != null ? ` ${(similarity * 100).toFixed(0)}%` : ''}`)
  const a = f.attributes
  if (a?.gender || a?.age_group) out.push([a.gender, a.age_group].filter(Boolean).join(', '))
  if (f.liveness) out.push(f.liveness.is_live ? 'live' : 'not live')
  if (a && ((a.sunglasses ?? 0) > 0.5 || (a.mask ?? 0) > 0.5 || (a.eyeglasses ?? 0) > 0.5)) {
    out.push(
      [(a.eyeglasses ?? 0) > 0.5 && 'glasses', (a.sunglasses ?? 0) > 0.5 && 'sunglasses', (a.mask ?? 0) > 0.5 && 'mask']
        .filter(Boolean)
        .join(', '),
    )
  }
  if (f.head_pose) out.push(`yaw ${f.head_pose.yaw.toFixed(0)}°`)
  return out
}

/** Draws boxes, labels, landmarks and mesh points over a picture shown at
 *  `scale` (canvas pixels per picture pixel). `mirror` is the shown width
 *  when the picture under the canvas is mirrored (the camera's self-view):
 *  the marks flip with it and the labels still read left to right. */
export function drawFaces(
  g: CanvasRenderingContext2D,
  scale: number,
  faces: { face: FaceResult; who?: PersonRef | null; similarity?: number | null; known?: boolean }[],
  mirror = 0,
): void {
  g.lineWidth = 2
  g.font = '600 13px system-ui, sans-serif'
  const fx = (x: number) => (mirror ? mirror - x : x)
  for (const { face, who, similarity, known } of faces) {
    const b = face.bbox.pixels
    const w = b.width * scale
    const h = b.height * scale
    const x = mirror ? mirror - (b.x * scale + w) : b.x * scale
    const y = b.y * scale
    const color = known ? '#22c55e' : face.liveness && !face.liveness.is_live ? '#ef4444' : '#f59e0b'
    g.strokeStyle = color
    g.strokeRect(x, y, w, h)
    g.fillStyle = color
    for (const p of face.mesh?.points ?? face.dense_landmarks?.points ?? []) {
      g.fillRect(fx(p[0] * scale) - 0.75, p[1] * scale - 0.75, 1.5, 1.5)
    }
    const lines = caption(face, who, similarity)
    let ty = y - 4 - (lines.length - 1) * 16
    if (ty < 14) ty = y + h + 16
    for (const line of lines) {
      const tw = g.measureText(line).width
      g.fillStyle = 'rgba(0,0,0,0.6)'
      g.fillRect(x - 1, ty - 13, tw + 8, 17)
      g.fillStyle = '#fff'
      g.fillText(line, x + 3, ty)
      ty += 16
    }
  }
}
