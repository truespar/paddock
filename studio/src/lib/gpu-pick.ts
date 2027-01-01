/** Which graphics cards a server takes: one, or for a model that is dealt
 *  over several, a set of them. A pick is written the way the config file and
 *  the estimate read it: NVML indexes, comma separated ("1" or "1,3"). */

/** No choice made. Not '': a Reka Select cannot hold an empty value. */
export const ANY_CARD = 'any'

export interface Card {
  index: number
  name: string
  mem_total?: number | null
  uuid: string | null
}

export interface CardChoice {
  value: string
  label: string
  hint?: string
}

/** The cards a pin from a config file names (indexes or UUIDs, comma
 *  separated); null when this machine does not show one of them. */
export function cardsIn(pin: string, cards: Card[]): Card[] | null {
  const named = pin
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => cards.find((c) => c.uuid === s || String(c.index) === s))
  return named.length && named.every((c) => c) ? (named as Card[]) : null
}

/** The pick that names these cards. */
export function pickOf(cards: Card[]): string {
  return cards.map((c) => c.index).join(',')
}

/** "GPU 1" or "GPUs 1 and 3". */
export function spokenCards(indexes: number[]): string {
  if (indexes.length < 2) return `GPU ${indexes[0] ?? '-'}`
  return `GPUs ${indexes.slice(0, -1).join(', ')} and ${indexes[indexes.length - 1]}`
}

/** Every set of `n` of them, in order. */
function setsOf(cards: Card[], n: number): Card[][] {
  if (!n) return [[]]
  return cards.flatMap((c, i) => setsOf(cards.slice(i + 1), n - 1).map((rest) => [c, ...rest]))
}

/** What the form offers a model that takes `need` cards. Several cards work
 *  at the pace of the slowest and hold what the smallest can, so only sets of
 *  the same card are offered where the machine has one. `pick`, from a file
 *  someone wrote by hand, stays on the list whatever it is. */
export function cardChoices(
  cards: Card[],
  need: number,
  pick: string,
  size: (bytes: number) => string,
): CardChoice[] {
  const choice = (set: Card[]): CardChoice => {
    const names = [...new Set(set.map((c) => c.name))].join(' + ')
    const each = set[0]?.mem_total
    return {
      value: pickOf(set),
      label: set.length > 1 ? `${spokenCards(set.map((c) => c.index))} - ${names}` : `${set[0]?.index} - ${names}`,
      hint: each ? (set.length > 1 ? `${set.length} x ${size(each)}` : size(each)) : undefined,
    }
  }
  const sets = setsOf(cards, need)
  const alike = sets.filter((s) => s.every((c) => c.name === s[0]?.name))
  const out = [
    { value: ANY_CARD, label: need > 1 ? 'Chosen by Paddock' : 'Driver default' },
    ...(alike.length ? alike : sets).map(choice),
  ]
  if (!out.some((o) => o.value === pick)) {
    const named = cardsIn(pick, cards)
    out.push(named ? choice(named) : { value: pick, label: pick })
  }
  return out
}

/** What the fit panel says of a model dealt over several cards, whose figures
 *  are one card's, and of its files that stay in the machine's memory. */
export function splitNote(
  est: { split?: { need: number; have: number; cards: number[] }; host_bytes?: number | null } | null | undefined,
  size: (bytes: number) => string,
): string | null {
  const parts: string[] = []
  const s = est?.split
  if (s && s.have < s.need)
    return `Needs ${s.need} graphics cards - this machine has ${s.have}. It will be refused at load.`
  if (s) parts.push(`Dealt over ${spokenCards(s.cards)} - this is what each of them holds.`)
  if (est?.host_bytes)
    parts.push(`${size(est.host_bytes)} of lookup tables stay in system memory, or are read from disk when that runs short.`)
  return parts.length ? parts.join(' ') : null
}
