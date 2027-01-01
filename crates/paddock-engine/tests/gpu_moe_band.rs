//! A decode walk's routed experts in one launch (slots 1218, 1219 and 1220),
//! in the formats it reads, NVFP4 and FP8: against the host's doubles to the
//! tolerance of tensor-core products over f16 rows, and bit for bit where it
//! has to hold - a pick's values whatever rows run beside its row and however
//! many (a decode tick's row is a verify row's), and whatever launch is still
//! at work as it starts.
//!
//! Gated on: CUDA device + a pack that elects the launch there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::{
    BandExperts, F8gPlane, GpuExecutor, MOE_BAND_ROWS, MoeBandRoom, Nvf4MoePlane,
};

const H: usize = 2048;
const FF: usize = 512;
const EXPERTS: usize = 256;
const K: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Nvf4,
    Fp8,
}

const FORMATS: [Format; 2] = [Format::Nvf4, Format::Fp8];

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..len).map(|_| lcg(&mut s) as u8).collect()
}

fn e4m3(b: u8) -> f64 {
    let (e, m) = (i32::from(b >> 3 & 15), f64::from(b & 7));
    let v = if e == 0 {
        m * 2f64.powi(-9)
    } else {
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    };
    if b & 0x80 != 0 { -v } else { v }
}

/// `[EXPERTS][out][k]` weights: the codes, the scales of each format, and the
/// device's planes of them.
struct Plane {
    out: usize,
    k: usize,
    codes: Vec<u8>,
    /// NVFP4: an e4m3 a 16
    fine: Vec<u8>,
    /// NVFP4: one an expert. FP8: one a 128x128
    coarse: Vec<f32>,
    nvf4: Option<Nvf4MoePlane>,
    fp8: Option<F8gPlane>,
}

impl Plane {
    fn new(e: &GpuExecutor, format: Format, seed: u64, out: usize, k: usize) -> Self {
        let rows = EXPERTS * out;
        let mut p = Self {
            out,
            k,
            codes: Vec::new(),
            fine: Vec::new(),
            coarse: Vec::new(),
            nvf4: None,
            fp8: None,
        };
        match format {
            Format::Nvf4 => {
                p.codes = bytes(seed, rows * k / 2);
                // scales over a few binades
                p.fine = bytes(seed + 1, rows * k / 16)
                    .iter()
                    .map(|b| 0x28 + b % 0x18)
                    .collect();
                p.coarse = (0..EXPERTS)
                    .map(|e| (1.0 + e as f32 / 256.0) / 512.0)
                    .collect();
                p.nvf4 = Some(
                    e.nvf4_moe_upload(&p.codes, &p.fine, &p.coarse, EXPERTS, out, k)
                        .unwrap(),
                );
            }
            Format::Fp8 => {
                // every code but the two that are no number, the small ones
                // among them
                p.codes = bytes(seed, rows * k)
                    .iter()
                    .map(|b| if b & 0x7f == 0x7f { b ^ 1 } else { *b })
                    .collect();
                p.coarse = bytes(seed + 1, rows / 128 * k / 128)
                    .iter()
                    .map(|b| (1.0 + f32::from(*b) / 99.0) / 4096.0)
                    .collect();
                p.fp8 = Some(
                    e.upload_f8g_plane(&p.codes, &p.coarse, EXPERTS, out, k)
                        .unwrap(),
                );
            }
        }
        p
    }

    /// Weight `[e][o][k]`.
    fn at(&self, e: usize, o: usize, k: usize) -> f64 {
        if self.fp8.is_some() {
            let by = self.coarse[(e * self.out + o) / 128 * (self.k / 128) + k / 128];
            return e4m3(self.codes[(e * self.out + o) * self.k + k]) * f64::from(by);
        }
        let at = (e * self.out + o) * self.k + k;
        let code = self.codes[at / 2] >> (at % 2 * 4) & 15;
        let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        let v = if code & 8 != 0 { -v } else { v };
        v * e4m3(self.fine[at / 16]) * f64::from(self.coarse[e])
    }
}

/// Gate, up and down of one layer.
struct Layer {
    planes: [Plane; 3],
}

impl Layer {
    fn new(e: &GpuExecutor, format: Format, seed: u64) -> Self {
        let planes = [
            Plane::new(e, format, seed, FF, H),
            Plane::new(e, format, seed + 2, FF, H),
            Plane::new(e, format, seed + 4, H, FF),
        ];
        Self { planes }
    }

    fn experts(&self) -> BandExperts<'_> {
        let p = &self.planes;
        if p[0].fp8.is_some() {
            return BandExperts::F8g([0, 1, 2].map(|i| p[i].fp8.as_ref().unwrap()));
        }
        BandExperts::Nvf4([0, 1, 2].map(|i| p[i].nvf4.as_ref().unwrap()))
    }
}

/// Rows with a few elements far above the rest, as a hidden state's are.
fn rows(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n * H)
        .map(|i| {
            let v = (lcg(&mut s) as f32 / (1u64 << 30) as f32) - 1.0;
            if i % 1777 == 0 { v * 60.0 } else { v }
        })
        .collect()
}

/// `K` distinct experts a row; `u^3` makes a few of them most rows'.
fn route(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    let mut idx = Vec::with_capacity(n * K);
    for _ in 0..n {
        let mut picks: Vec<u32> = Vec::with_capacity(K);
        while picks.len() < K {
            let u = lcg(&mut s) as f64 / (1u64 << 31) as f64;
            let e = (u.powi(3) * EXPERTS as f64) as u32 % EXPERTS as u32;
            if !picks.contains(&e) {
                picks.push(e);
            }
        }
        idx.extend(picks);
    }
    idx
}

struct Walk<'a> {
    e: &'a GpuExecutor,
    layer: Layer,
    x: Vec<f32>,
    idx: Vec<u32>,
    weight: Vec<f32>,
}

impl Walk<'_> {
    /// The partials of the rows `pick`, in that order, in one launch.
    fn band(&self, room: &mut MoeBandRoom, pick: &[usize]) -> Vec<f32> {
        let (e, n) = (self.e, pick.len());
        let gather = |v: &[f32], w: usize| -> Vec<f32> {
            pick.iter()
                .flat_map(|&r| v[r * w..][..w].to_vec())
                .collect()
        };
        let idx: Vec<u32> = pick
            .iter()
            .flat_map(|&r| self.idx[r * K..][..K].to_vec())
            .collect();
        let mut part = e.to_device(&vec![f32::NAN; n * K * H]).unwrap();
        let mut act = e.alloc(n * K * FF).unwrap();
        e.moe_band(
            self.layer.experts(),
            &e.to_device_u32(&idx).unwrap(),
            &e.to_device(&gather(&self.weight, K)).unwrap(),
            &e.to_device(&gather(&self.x, H)).unwrap(),
            &mut act,
            &mut part,
            room,
            (0, n),
        )
        .unwrap();
        e.to_host(&part).unwrap()
    }

    /// Pick `slot` of the walk in doubles.
    fn host(&self, slot: usize) -> Vec<f64> {
        let [gate, up, down] = &self.layer.planes;
        let expert = self.idx[slot] as usize;
        let x = &self.x[slot / K * H..][..H];
        let dot = |p: &Plane, o: usize, x: &dyn Fn(usize) -> f64| -> f64 {
            (0..p.k).map(|k| p.at(expert, o, k) * x(k)).sum()
        };
        let act: Vec<f64> = (0..FF)
            .map(|o| {
                let g = dot(gate, o, &|k| f64::from(x[k]));
                g / (1.0 + (-g).exp()) * dot(up, o, &|k| f64::from(x[k]))
            })
            .collect();
        (0..H)
            .map(|o| dot(down, o, &|k| act[k]) * f64::from(self.weight[slot]))
            .collect()
    }
}

/// Why there is no room for the launch: a pack without slots 1218 - 1220 is
/// missing them; one with them is on a device that does not elect it.
fn declined(e: &GpuExecutor) {
    let in_pack = e.kernels().is_ok_and(|k| {
        k.moe_band_room.is_some() && k.nvf4_moe_band.is_some() && k.f8g_moe_band.is_some()
    });
    if in_pack {
        common::gb10_only(e, "the routed experts' one launch (slot 1219)");
    } else {
        common::missing(
            "pack has no routed experts' one launch (slots 1218 - 1220; rebuild packs/cuda)",
        );
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

#[test]
fn routed_experts_in_one_launch() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = e.moe_band_room((H, FF, EXPERTS, K)).unwrap() else {
        declined(&e);
        return;
    };
    // experts of another shape are not its own
    assert!(e.moe_band_room((H, FF, EXPERTS, K + 2)).unwrap().is_none());
    let n = MOE_BAND_ROWS;
    for format in FORMATS {
        let w = Walk {
            e: &e,
            layer: Layer::new(&e, format, 1),
            x: rows(11, n),
            idx: route(13, n),
            weight: (0..n * K).map(|i| 0.2 - 0.02 * (i % K) as f32).collect(),
        };
        let all: Vec<usize> = (0..n).collect();
        let full = w.band(&mut room, &all);
        for slot in [0, 13, 100, n * K - 1] {
            let (mut off, mut size) = (0.0f64, 0.0f64);
            for (got, want) in full[slot * H..][..H].iter().zip(w.host(slot)) {
                off += (f64::from(*got) - want).powi(2);
                size += want.powi(2);
            }
            let off = (off / size).sqrt();
            assert!(
                off < 2e-3,
                "{format:?}, pick {slot}: {off:.1e} of its size off"
            );
        }

        // a row among others, at every width and each from another place, so
        // that its experts' columns hold other picks
        for m in 1..=n {
            let pick: Vec<usize> = (0..m).map(|i| (i * 7 + m * 5) % n).collect();
            let got = w.band(&mut room, &pick);
            for (i, &r) in pick.iter().enumerate() {
                assert!(
                    same(&got[i * K * H..][..K * H], &full[r * K * H..][..K * H]),
                    "{format:?}: row {r} as the {i}. of {m} is not the {n}-row walk's"
                );
            }
        }

        // on the share of the SMs that a walk has beside a prompt's, down to a
        // block that does it all
        for sms in [1, 5, 24] {
            e.lane_share(sms, 0, false).unwrap();
            let got = w.band(&mut room, &all);
            e.lane_share(0, 0, false).unwrap();
            assert!(same(&got, &full), "{format:?}: {sms} SMs give other sums");
        }
    }
}

/// Rows that are no numbers any more come with the first expert eight times
/// (what the routing's top-k leaves them). A stream's round of those is more
/// picks of it than there are rows: the others keep their bits.
#[test]
fn rows_of_no_numbers_spoil_themselves_alone() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = e.moe_band_room((H, FF, EXPERTS, K)).unwrap() else {
        declined(&e);
        return;
    };
    let n = MOE_BAND_ROWS;
    let mut w = Walk {
        e: &e,
        layer: Layer::new(&e, Format::Nvf4, 71),
        x: rows(73, n),
        idx: route(79, n),
        weight: (0..n * K).map(|i| 0.2 - 0.02 * (i % K) as f32).collect(),
    };
    let all: Vec<usize> = (0..n).collect();
    let want = w.band(&mut room, &all);
    let bad = 8..24;
    w.x[bad.start * H..bad.end * H].fill(f32::NAN);
    w.idx[bad.start * K..bad.end * K].fill(0);
    let got = w.band(&mut room, &all);
    for r in 0..n {
        let of = |v: &[f32]| v[r * K * H..][..K * H].to_vec();
        if bad.contains(&r) {
            assert!(of(&got)[..H].iter().all(|v| v.is_nan()), "row {r}");
        } else {
            assert!(same(&of(&got), &of(&want)), "row {r} is another");
        }
    }
}

/// Launch on launch with nothing between them, of the formats in turns, each
/// starting while the one before it ends: the bits of a launch at a time.
#[test]
fn launches_that_overlap() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = e.moe_band_room((H, FF, EXPERTS, K)).unwrap() else {
        declined(&e);
        return;
    };
    let layers = [0, 1].map(|i| Layer::new(&e, FORMATS[i], 21 + 10 * i as u64));
    let widths = [1usize, 4, 26, 2, 64, 8, 1, 1, 41];
    let inputs: Vec<_> = widths
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let seed = 100 + 10 * i as u64;
            let weight: Vec<f32> = (0..n * K).map(|i| 0.1 + 0.01 * (i % K) as f32).collect();
            (
                e.to_device_u32(&route(seed, n)).unwrap(),
                e.to_device(&weight).unwrap(),
                e.to_device(&rows(seed + 1, n)).unwrap(),
            )
        })
        .collect();
    let mut act = e.alloc(MOE_BAND_ROWS * K * FF).unwrap();
    let mut walk = |apart: bool| -> Vec<Vec<f32>> {
        let mut parts: Vec<_> = widths
            .iter()
            .map(|n| e.to_device(&vec![f32::NAN; n * K * H]).unwrap())
            .collect();
        e.synchronize().unwrap();
        for (i, (&n, (idx, weight, x))) in widths.iter().zip(&inputs).enumerate() {
            let of = layers[i % layers.len()].experts();
            e.moe_band(
                of,
                idx,
                weight,
                x,
                &mut act,
                &mut parts[i],
                &mut room,
                (0, n),
            )
            .unwrap();
            if apart {
                e.synchronize().unwrap();
            }
        }
        parts.iter().map(|p| e.to_host(p).unwrap()).collect()
    };
    let one = walk(true);
    for round in 0..8 {
        for (i, (a, b)) in walk(false).iter().zip(&one).enumerate() {
            assert!(
                same(a, b) && a.iter().all(|v| v.is_finite()),
                "round {round}, launch {i} ({} rows) beside its neighbours",
                widths[i]
            );
        }
    }
}

/// A row or two, launch after launch, while another stream takes the memory and
/// a share of the SMs: every block then gets its words at a rate of its own,
/// and all of them have to end, a round's last launch with the bits it has
/// alone. (That a block's gate and up never wait for a place that its down
/// holds follows from the order of its steps, in `band.cuh`, where the compiler
/// checks no more of it than that a task of either kind is as many steps: a
/// load that brings such a wait about is a matter of luck.) A launch that has
/// not ended after two minutes ends the test binary, under this test's name.
#[test]
fn launches_that_wait_for_the_memory() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = e.moe_band_room((H, FF, EXPERTS, K)).unwrap() else {
        declined(&e);
        return;
    };
    let other = e.fork_stream_at(true).unwrap();
    let mut junk = other.to_device(&vec![0.0f32; 1 << 24]).unwrap();
    // a launch that never ends would keep the test for good
    let (over, ended) = std::sync::mpsc::channel::<()>();
    let watch = std::thread::spawn(move || {
        let wait = std::time::Duration::from_secs(120);
        if ended.recv_timeout(wait) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            eprintln!(
                "launches_that_wait_for_the_memory: a launch of the routed experts has not \
                 ended in {wait:?}; this ends the test binary"
            );
            std::process::exit(1);
        }
    });
    let mut s = 5u64;
    for format in FORMATS {
        let layer = Layer::new(&e, format, 41);
        let walks: Vec<_> = (0..12)
            .map(|i| {
                let n = 1 + i as usize % 3;
                (
                    n,
                    e.to_device_u32(&route(200 + i, n)).unwrap(),
                    e.to_device(&vec![0.125; n * K]).unwrap(),
                    e.to_device(&rows(300 + i, n)).unwrap(),
                )
            })
            .collect();
        let mut act = e.alloc(3 * K * FF).unwrap();
        let mut part = e.alloc(3 * K * H).unwrap();
        // each walk's picks with nothing beside it
        let alone: Vec<Vec<f32>> = walks
            .iter()
            .map(|(n, idx, weight, x)| {
                e.moe_band(
                    layer.experts(),
                    idx,
                    weight,
                    x,
                    &mut act,
                    &mut part,
                    &mut room,
                    (0, *n),
                )
                .unwrap();
                e.to_host(&part).unwrap()[..n * K * H].to_vec()
            })
            .collect();
        for round in 0..200 {
            let mut last = 0;
            for _ in 0..20 {
                if lcg(&mut s).is_multiple_of(2) {
                    let n = 1usize << (16 + lcg(&mut s) % 9);
                    other.scale(&mut junk, 1.0, n).unwrap();
                }
                last = lcg(&mut s) as usize % walks.len();
                let (n, idx, weight, x) = &walks[last];
                e.moe_band(
                    layer.experts(),
                    idx,
                    weight,
                    x,
                    &mut act,
                    &mut part,
                    &mut room,
                    (0, *n),
                )
                .unwrap();
            }
            e.synchronize().unwrap();
            other.synchronize().unwrap();
            // the round's last launch began while the one before it ran
            let want = &alone[last];
            assert!(
                same(&e.to_host(&part).unwrap()[..want.len()], want),
                "{format:?}, round {round}: a launch of {} rows beside the other stream's \
                 load is not the launch alone",
                walks[last].0
            );
        }
    }
    over.send(()).unwrap();
    watch.join().unwrap();
}
