// A person's gallery picture - the first face crop stored with them - which
// a match is shown beside: fetched once per person and kept while the page
// is open, so a camera naming someone ten times a second asks once.
// Galleries made in the Studio keep their crops; one made without them
// answers with no picture, and the match shows the name alone.
import { reactive } from 'vue'
import type { FacesApi } from '@/lib/faces'

export function usePersonPictures(api: () => FacesApi) {
  // '' while asked or when the person has none; the image's URL otherwise
  const urls = reactive(new Map<string, string>())
  const key = (collection: string, person: string) => `${collection}/${person}`

  /** Asks for the person's picture unless it was asked for already. */
  function want(collection: string, person: string): void {
    const k = key(collection, person)
    if (!collection || urls.has(k)) return
    urls.set(k, '')
    const a = api()
    a.faces(collection, person)
      .then((f) => {
        if (f[0]) urls.set(k, a.faceImage(collection, person, f[0].id))
      })
      .catch(() => urls.delete(k))
  }

  /** The picture's URL, or null until there is one. */
  function picture(collection: string, person: string): string | null {
    return urls.get(key(collection, person)) || null
  }

  /** Forget a person (pictures added or removed), so the next want asks again. */
  function forget(collection: string, person: string): void {
    urls.delete(key(collection, person))
  }

  return { want, picture, forget }
}
