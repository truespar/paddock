//! One model over several graphics cards: which cards a server takes, and how
//! its memory is counted on each.
//!
//! Every card of such a server holds the same share, so the card with the
//! least room decides the fit, and the cards should be alike: the slowest sets
//! the pace of all of them.

use crate::telemetry::GpuSnapshot;

/// The cards a `gpu` selector names (NVML indexes, UUIDs, or a comma list of
/// either), as NVML indexes in the selector's order. A card the box does not
/// have is left out.
pub fn named(sel: &str, snap: &GpuSnapshot) -> Vec<u32> {
    sel.split(',')
        .map(str::trim)
        .filter_map(|s| {
            let of = |f: &dyn Fn(&crate::telemetry::GpuInfo) -> bool| {
                snap.gpus.iter().find(|g| f(g)).map(|g| g.index)
            };
            of(&|g| g.uuid.as_deref() == Some(s)).or_else(|| {
                let index = s.parse::<u32>().ok()?;
                of(&|g| g.index == index)
            })
        })
        .collect()
}

/// The `n` cards a server takes when nobody chose: alike, and of those the
/// ones with the most room by `free`. Fewer than `n` alike falls back to the
/// roomiest of all; `None` when the box has fewer than `n`.
pub fn elect(snap: &GpuSnapshot, n: usize, free: impl Fn(u32) -> u64) -> Option<Vec<u32>> {
    let roomiest = |name: Option<&str>| -> Option<(u64, Vec<u32>)> {
        let of = snap
            .gpus
            .iter()
            .filter(|g| name.is_none_or(|n| g.name == n));
        let mut all: Vec<(u64, u32)> = of.map(|g| (free(g.index), g.index)).collect();
        all.sort_by_key(|&(free, index)| (std::cmp::Reverse(free), index));
        all.truncate(n);
        let least = all.last().filter(|_| all.len() == n)?.0;
        let mut cards: Vec<u32> = all.into_iter().map(|c| c.1).collect();
        cards.sort_unstable();
        Some((least, cards))
    };
    snap.gpus
        .iter()
        .filter_map(|g| roomiest(Some(&g.name)))
        // the first of equals, so the same box always answers the same
        .reduce(|best, one| if one.0 > best.0 { one } else { best })
        .or_else(|| roomiest(None))
        .map(|(_, cards)| cards)
}

/// "GPU 1" or "GPUs 1 and 3".
pub fn spoken(cards: &[u32]) -> String {
    match cards {
        [one] => format!("GPU {one}"),
        [most @ .., last] => {
            let most: Vec<String> = most.iter().map(u32::to_string).collect();
            format!("GPUs {} and {last}", most.join(", "))
        }
        [] => "no GPU".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::GpuInfo;

    fn snap(names: &[&str]) -> GpuSnapshot {
        GpuSnapshot {
            available: true,
            gpus: (0..)
                .zip(names)
                .map(|(index, name)| GpuInfo {
                    index,
                    name: (*name).into(),
                    uuid: Some(format!("GPU-{index}")),
                    ..Default::default()
                })
                .collect(),
            ts: 0,
        }
    }

    #[test]
    fn a_selector_names_cards_by_index_or_uuid() {
        let s = snap(&["A", "A", "A", "A"]);
        assert_eq!(named("1,3", &s), [1, 3]);
        assert_eq!(named("GPU-3, 0", &s), [3, 0]);
        assert_eq!(named("7,2", &s), [2]);
        assert!(named("", &s).is_empty());
    }

    #[test]
    fn the_roomiest_cards_alike_are_taken() {
        let four = snap(&["A", "A", "A", "A"]);
        let free = [4u64, 90, 3, 80];
        assert_eq!(elect(&four, 2, |i| free[i as usize]), Some(vec![1, 3]));
        // nothing to choose by: the first ones
        assert_eq!(elect(&four, 2, |_| 5), Some(vec![0, 1]));
        // the roomiest pair is not alike
        let mixed = snap(&["B", "A", "C", "A"]);
        assert_eq!(
            elect(&mixed, 2, |i| [99, 50, 98, 40][i as usize]),
            Some(vec![1, 3])
        );
        // no two alike: still two cards
        let odd = snap(&["A", "B", "C"]);
        assert_eq!(
            elect(&odd, 2, |i| [10, 30, 20][i as usize]),
            Some(vec![1, 2])
        );
        assert_eq!(elect(&snap(&["A"]), 2, |_| 99), None);
    }

    #[test]
    fn cards_are_spoken_plainly() {
        assert_eq!(spoken(&[1]), "GPU 1");
        assert_eq!(spoken(&[1, 3]), "GPUs 1 and 3");
        assert_eq!(spoken(&[0, 1, 3]), "GPUs 0, 1 and 3");
    }
}
