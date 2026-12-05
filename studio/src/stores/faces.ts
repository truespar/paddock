import { defineStore } from 'pinia'
import { ref } from 'vue'

/** The Faces page: the faces endpoint it talks to, chosen in the header's
 *  model picker while the page is open (as on Masks and Tables) - 0 until a
 *  faces bundle is running - and the open gallery (the galleries list's
 *  choice) the live camera and the picture are matched against, kept across
 *  visits. */
export const useFacesStore = defineStore('faces', () => {
  const port = ref(0)
  const collection = ref('')
  return { port, collection }
})
