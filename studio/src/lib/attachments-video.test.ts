import { describe, expect, it } from 'vitest'
import { isVideoFile } from './attachments'
import { isAudioFile } from './transcribe'

describe('a movie is told from a clip', () => {
  it('takes MP4 and QuickTime by their type', () => {
    expect(isVideoFile({ type: 'video/mp4', name: 'demo.mp4' })).toBe(true)
    expect(isVideoFile({ type: 'video/quicktime', name: 'IMG_0001.MOV' })).toBe(true)
    expect(isVideoFile({ type: 'video/x-m4v', name: 'talk.m4v' })).toBe(true)
  })

  it('leaves an audio-typed .mp4 and a recording to the audio rules', () => {
    // a podcast saved as .mp4 and a microphone recording are clips
    expect(isVideoFile({ type: 'audio/mp4', name: 'episode.mp4' })).toBe(false)
    expect(isVideoFile({ type: 'video/webm', name: '' })).toBe(false)
    expect(isAudioFile({ type: 'video/webm', name: '' })).toBe(true)
  })

  it('reads the name only when the browser could not type the file', () => {
    expect(isVideoFile({ type: '', name: 'clip.MOV' })).toBe(true)
    expect(isVideoFile({ type: '', name: 'clip.mp4' })).toBe(true)
    expect(isVideoFile({ type: '', name: 'notes.txt' })).toBe(false)
    expect(isVideoFile({ type: 'application/octet-stream', name: 'clip.mp4' })).toBe(true)
  })
})
