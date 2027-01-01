import { describe, expect, it } from 'vitest'
import { ANY_CARD, cardChoices, cardsIn, pickOf, splitNote, spokenCards, type Card } from './gpu-pick'

const pro = (index: number): Card => ({ index, name: 'RTX PRO 6000', mem_total: 96, uuid: `GPU-${index}` })
const box = [pro(0), pro(1), { index: 2, name: 'RTX 5090', mem_total: 32, uuid: 'GPU-2' }, pro(3)]
const size = (n: number) => `${n} GB`

describe('which cards a server takes', () => {
  it('reads a pin of indexes, UUIDs or both', () => {
    expect(pickOf(cardsIn('1', box)!)).toBe('1')
    expect(pickOf(cardsIn('GPU-1, 3', box)!)).toBe('1,3')
    // a card this machine does not show is not quietly left out
    expect(cardsIn('1,GPU-9', box)).toBeNull()
    expect(cardsIn('', box)).toBeNull()
  })
  it('offers one card for a model that takes one', () => {
    const c = cardChoices(box, 1, ANY_CARD, size)
    expect(c.map((o) => o.value)).toEqual([ANY_CARD, '0', '1', '2', '3'])
    expect(c[0].label).toBe('Driver default')
    expect(c[2]).toEqual({ value: '1', label: '1 - RTX PRO 6000', hint: '96 GB' })
  })
  it('offers sets of the same card for a model dealt over two', () => {
    const c = cardChoices(box, 2, ANY_CARD, size)
    expect(c.map((o) => o.value)).toEqual([ANY_CARD, '0,1', '0,3', '1,3'])
    expect(c[0].label).toBe('Chosen by Paddock')
    expect(c[3]).toEqual({ value: '1,3', label: 'GPUs 1 and 3 - RTX PRO 6000', hint: '2 x 96 GB' })
  })
  it('offers what there is when no two cards are alike', () => {
    expect(cardChoices(box.slice(1, 3), 2, ANY_CARD, size).map((o) => o.value)).toEqual([ANY_CARD, '1,2'])
    expect(cardChoices(box.slice(0, 1), 2, ANY_CARD, size).map((o) => o.value)).toEqual([ANY_CARD])
  })
  it('keeps a pick the list would not offer', () => {
    const c = cardChoices(box, 1, '1,3', size)
    expect(c[c.length - 1].label).toBe('GPUs 1 and 3 - RTX PRO 6000')
    expect(cardChoices(box, 1, 'GPU-9', size).pop()).toEqual({ value: 'GPU-9', label: 'GPU-9' })
  })
  it('names them in a sentence', () => {
    expect(spokenCards([1])).toBe('GPU 1')
    expect(spokenCards([0, 1, 3])).toBe('GPUs 0, 1 and 3')
  })
  it('says whose figures they are, and when there are too few cards', () => {
    const split = { need: 2, have: 4, cards: [1, 3] }
    expect(splitNote({ split, host_bytes: 127 }, size)).toBe(
      'Dealt over GPUs 1 and 3 - this is what each of them holds. 127 GB of lookup tables stay in system memory, or are read from disk when that runs short.',
    )
    expect(splitNote({ split: { need: 2, have: 1, cards: [] }, host_bytes: 127 }, size)).toBe(
      'Needs 2 graphics cards - this machine has 1. It will be refused at load.',
    )
    expect(splitNote({}, size)).toBeNull()
  })
})
