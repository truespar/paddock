//! How a growth takes pages back from the prefix cache, on the host.

use super::*;

/// The cache of a pool of `pages`, with the places `enable_batch` gives it.
fn cache_over(pages: u32) -> (KvPool, PagedRadix) {
    let mut cache = PagedRadix::new();
    cache.set_state_capacity(SWA_CKPT_SLOTS as u32);
    (KvPool::with_blocks(pages), cache)
}

/// What `paged_prefix_store` files: the pages, and a window every 128 rows.
fn file(cache: &mut PagedRadix, pool: &mut KvPool, prompt: &[u32], of: &BlockTable) {
    cache.insert(prompt, of.blocks(), pool);
    for pos in (128..=prompt.len()).step_by(128) {
        cache.attach_state(prompt, pos);
    }
}

/// Prompts with nothing in common, one after another: each leaves its
/// pages in the cache, and the next takes them back. The conversation in
/// slot 1 has the oldest pages of all. They stay, and so does the
/// checkpoint its next turn resumes at, also when the pool is dry.
#[test]
fn a_short_pool_takes_cached_pages_back() {
    let (mut pool, mut cache) = cache_over(256);
    let [mut slot, mut live] = [BlockTable::new(), BlockTable::new()];
    let talk: Vec<u32> = (0..1600).collect();
    assert!(grow_table(&mut live, 1599, &mut pool, Some(&mut cache)));
    file(&mut cache, &mut pool, &talk, &live);
    for p in 1..20 {
        let prompt: Vec<u32> = (0..1000).map(|t| 10_000 * p + t).collect();
        let backed = grow_table(&mut slot, 999, &mut pool, Some(&mut cache));
        assert!(backed, "prompt {p}: {} pages free", pool.free_blocks());
        file(&mut cache, &mut pool, &prompt, &slot);
        slot.clear(&mut pool);
    }
    // the 156 pages that are not the conversation's, and one more
    let (last, past) = (156 * BLOCK_TOKENS - 1, 156 * BLOCK_TOKENS);
    assert!(grow_table(&mut slot, last, &mut pool, Some(&mut cache)));
    assert!(!grow_table(&mut slot, past, &mut pool, Some(&mut cache)));
    assert_eq!(slot.blocks().len(), 156);
    let next = cache.match_full(&talk);
    assert_eq!(next.blocks, live.blocks()[..99]);
    assert_eq!(next.ckpt.map(|(pos, _)| pos), Some(1536));
}

/// A prompt that has lost its checkpoints to others cannot be resumed at:
/// its pages go first, though it came last.
#[test]
fn pages_no_prompt_can_resume_at_go_first() {
    let (mut pool, mut cache) = cache_over(128);
    let mut slot = BlockTable::new();
    let prompt = |from: u32| -> Vec<u32> { (from..from + 1000).collect() };
    assert!(grow_table(&mut slot, 999, &mut pool, Some(&mut cache)));
    file(&mut cache, &mut pool, &prompt(0), &slot);
    slot.clear(&mut pool);
    assert!(grow_table(&mut slot, 999, &mut pool, Some(&mut cache)));
    cache.insert(&prompt(5000), slot.blocks(), &mut pool);
    slot.clear(&mut pool);
    assert!(grow_table(&mut slot, 999, &mut pool, Some(&mut cache)));
    let resumes = cache.match_full(&prompt(0)).ckpt.map(|(pos, _)| pos);
    assert_eq!(resumes, Some(896));
}

/// A second turn resumes at 896 of 1000 and reads the rest into pages of
/// its own: the first turn's stay in the cache, above the new ones. The
/// reply still gets the whole window, which is all the pool holds.
#[test]
fn a_second_turn_gets_its_whole_window() {
    let (mut pool, mut cache) = cache_over(128);
    let mut slot = BlockTable::new();
    let turn: Vec<u32> = (0..1040).collect();
    assert!(grow_table(&mut slot, 999, &mut pool, Some(&mut cache)));
    file(&mut cache, &mut pool, &turn[..1000], &slot);
    slot.clear(&mut pool);
    let m = cache.match_full(&turn);
    assert_eq!(m.ckpt.map(|(pos, _)| pos), Some(896));
    slot.share_prefix(&m.blocks[..896 / BLOCK_TOKENS], &mut pool);
    assert!(grow_table(&mut slot, 1039, &mut pool, Some(&mut cache)));
    file(&mut cache, &mut pool, &turn, &slot);
    let backed = grow_table(&mut slot, 2047, &mut pool, Some(&mut cache));
    assert!(backed, "{} of 128 pages", slot.blocks().len());
}
