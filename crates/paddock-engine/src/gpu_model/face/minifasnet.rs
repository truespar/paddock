//! MiniFASNet (Minivision's Silent-Face-Anti-Spoofing, Apache-2.0): the
//! silent face anti-spoofing nets UniFace serves - V2 on a 2.7x box crop and
//! V1SE (squeeze-and-excitation in each residual group's last block) on a
//! 4.0x one, 80 x 80 BGR in, unnormalized (0-255), three classes out
//! (1 = a live face). Pruned widths straight from the checkpoint (13, 26,
//! 103, 231, 308 channels...), each padded here to a multiple of 8 with
//! zero weights - a padded channel is 0 through every conv, BatchNorm fold
//! (its bias is 0 too), PReLU and residual, so it never reaches the logits.
//!
//! MobileFaceNet - the unpruned net this family comes from, at 112 x 112 -
//! loads and runs here too (eDifFIQA(T)'s backbone): the same module names,
//! the side read off conv_6_dw's kernel (side / 16), no `prob` (its output is
//! the Linear + BatchNorm1d embedding).
//!
//! Layout (`model_lib/MiniFASNet.py`): conv1 3x3 / 2 + BN + PReLU, conv2_dw
//! depthwise 3x3 + BN + PReLU, then Depth_Wise units (1x1 + BN + PReLU ->
//! depthwise 3x3 + BN + PReLU -> 1x1 + BN, a residual inside the groups,
//! stride 2 between them: 40 -> 20 -> 10 -> 5), conv_6_sep 1x1 + BN + PReLU
//! to 512, conv_6_dw depthwise 5x5 valid + BN, Linear(512 -> 128) +
//! BatchNorm1d (folded together), Linear(128 -> 3).

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Buf, GpuModelError, Pool};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor, Nhwc,
    PdFaceStem,
};

/// The anti-spoofing nets' input side.
pub const SIDE: usize = 80;

fn pad8(c: usize) -> usize {
    c.div_ceil(8) * 8
}

/// A conv (k x k, groups 1) with its BatchNorm folded, widths padded.
struct Pw {
    w: Buf,
    b: CudaSlice<f32>,
    alpha: Option<CudaSlice<f32>>,
    cin: usize,
    cout: usize,
    k: usize,
}

/// A depthwise conv with its BatchNorm folded, width padded.
struct Dw {
    w: CudaSlice<f32>,
    b: CudaSlice<f32>,
    alpha: Option<CudaSlice<f32>>,
    c: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

struct Se {
    /// the squeeze: a depthwise mean over the whole plane
    mean: CudaSlice<f32>,
    zero: CudaSlice<f32>,
    fc1: Pw,
    fc2: Pw,
}

struct Unit {
    conv: Pw,
    dw: Dw,
    project: Pw,
    residual: bool,
    se: Option<Se>,
}

pub(super) struct MiniFas {
    class: FaceClass,
    stem_w: CudaSlice<f32>,
    stem_b: CudaSlice<f32>,
    stem_a: CudaSlice<f32>,
    conv2: Dw,
    units: Vec<Unit>,
    sep: Pw,
    dw6: Dw,
    fc: Pw,
    /// the classifier (MiniFASNet); MobileFaceNet ends at `fc`
    prob: Option<Pw>,
    side: usize,
}

fn shape(rd: &Reader<'_>, name: &str) -> Result<Vec<usize>, GpuModelError> {
    rd.st
        .tensor(name)
        .map(|(t, _)| t.shape.clone())
        .ok_or_else(|| GpuModelError::MissingMeta(format!("{} tensor {name}", rd.what)))
}

/// (scale, bias) of `bn` padded to `cp`; padded channels 0 / 0.
fn bn_pad(
    rd: &Reader<'_>,
    bn: Option<&str>,
    c: usize,
    cp: usize,
) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
    let (mut s, mut b) = match bn {
        Some(p) => rd.bn(p, c)?,
        None => (vec![1.0; c], vec![0.0; c]),
    };
    s.resize(cp, 0.0);
    b.resize(cp, 0.0);
    Ok((s, b))
}

fn alpha_pad(
    rd: &mut Reader<'_>,
    name: Option<&str>,
    c: usize,
    cp: usize,
) -> Result<Option<CudaSlice<f32>>, GpuModelError> {
    match name {
        None => Ok(None),
        Some(n) => {
            let mut a = rd.f32s(n, &[c])?;
            a.resize(cp, 0.0);
            Ok(Some(rd.dev(&a)?))
        }
    }
}

/// A groups-1 conv `w` [cout][cin][k][k] (+ `bn`, + `prelu`) as padded
/// `[cout8][k][k][cin8]`.
fn pw(
    rd: &mut Reader<'_>,
    class: FaceClass,
    w: &str,
    bn: Option<&str>,
    prelu: Option<&str>,
) -> Result<Pw, GpuModelError> {
    let s = shape(rd, w)?;
    let (cout, cin, k) = match s.as_slice() {
        [o, i, k1, k2] if k1 == k2 => (*o, *i, *k1),
        [o, i] => (*o, *i, 1),
        _ => {
            return Err(GpuModelError::Unsupported(format!(
                "{} {w}: shape {s:?}",
                rd.what
            )));
        }
    };
    let raw = rd.f32s(w, &s)?;
    let (cp, op) = (pad8(cin), pad8(cout));
    let (scale, bias) = bn_pad(rd, bn, cout, op)?;
    let mut out = vec![0f32; op * k * k * cp];
    for o in 0..cout {
        for c in 0..cin {
            for t in 0..k * k {
                out[(o * k * k + t) * cp + c] = raw[(o * cin + c) * k * k + t] * scale[o];
            }
        }
    }
    Ok(Pw {
        w: rd.wdev(&out, class, w)?,
        b: rd.dev(&bias)?,
        alpha: alpha_pad(rd, prelu, cout, op)?,
        cin: cp,
        cout: op,
        k,
    })
}

/// A depthwise conv `w` [c][1][k][k] (+ `bn`, + `prelu`) as padded [c8][k * k].
fn dw(
    rd: &mut Reader<'_>,
    w: &str,
    bn: &str,
    prelu: Option<&str>,
    stride: usize,
    pad: usize,
) -> Result<Dw, GpuModelError> {
    let s = shape(rd, w)?;
    let (c, k) = match s.as_slice() {
        [c, 1, k1, k2] if k1 == k2 => (*c, *k1),
        _ => {
            return Err(GpuModelError::Unsupported(format!(
                "{} {w}: shape {s:?}",
                rd.what
            )));
        }
    };
    let raw = rd.f32s(w, &s)?;
    let cp = pad8(c);
    let (scale, bias) = bn_pad(rd, Some(bn), c, cp)?;
    let mut out = vec![0f32; cp * k * k];
    for (i, v) in raw.iter().enumerate() {
        out[i] = v * scale[i / (k * k)];
    }
    Ok(Dw {
        w: rd.dev(&out)?,
        b: rd.dev(&bias)?,
        alpha: alpha_pad(rd, prelu, c, cp)?,
        c: cp,
        k,
        stride,
        pad,
    })
}

fn unit(
    rd: &mut Reader<'_>,
    class: FaceClass,
    p: &str,
    stride: usize,
    residual: bool,
    side: usize,
) -> Result<Unit, GpuModelError> {
    let conv = pw(
        rd,
        class,
        &format!("{p}.conv.conv.weight"),
        Some(&format!("{p}.conv.bn")),
        Some(&format!("{p}.conv.prelu.weight")),
    )?;
    let dwc = dw(
        rd,
        &format!("{p}.conv_dw.conv.weight"),
        &format!("{p}.conv_dw.bn"),
        Some(&format!("{p}.conv_dw.prelu.weight")),
        stride,
        1,
    )?;
    let project = pw(
        rd,
        class,
        &format!("{p}.project.conv.weight"),
        Some(&format!("{p}.project.bn")),
        None,
    )?;
    let se = if rd.has(&format!("{p}.se_module.fc1.weight")) {
        let c = project.cout;
        let hw = side * side;
        let mean = rd.dev(&vec![1.0 / hw as f32; c * hw])?;
        let zero = rd.dev(&vec![0.0; c])?;
        Some(Se {
            mean,
            zero,
            fc1: pw(
                rd,
                class,
                &format!("{p}.se_module.fc1.weight"),
                Some(&format!("{p}.se_module.bn1")),
                None,
            )?,
            fc2: pw(
                rd,
                class,
                &format!("{p}.se_module.fc2.weight"),
                Some(&format!("{p}.se_module.bn2")),
                None,
            )?,
        })
    } else {
        None
    };
    Ok(Unit {
        conv,
        dw: dwc,
        project,
        residual,
        se,
    })
}

impl MiniFas {
    /// `prefix` names the net in the file ("" for Minivision's checkpoints,
    /// `base_model` for eDifFIQA(T)'s).
    pub(super) fn load(
        rd: &mut Reader<'_>,
        class: FaceClass,
        prefix: &str,
    ) -> Result<Self, GpuModelError> {
        let nm = |s: &str| {
            if prefix.is_empty() {
                s.to_owned()
            } else {
                format!("{prefix}.{s}")
            }
        };
        let k6 = shape(rd, &nm("conv_6_dw.conv.weight"))?;
        let side = 16 * k6.get(2).copied().unwrap_or(0);
        if !matches!(side, 80 | 112) {
            return Err(GpuModelError::Unsupported(format!(
                "{}: conv_6_dw {k6:?}",
                rd.what
            )));
        }
        let s0 = shape(rd, &nm("conv1.conv.weight"))?;
        let c0 = s0[0];
        if s0 != [c0, 3, 3, 3] || c0 % 8 != 0 {
            return Err(GpuModelError::Unsupported(format!(
                "{}: stem {s0:?}",
                rd.what
            )));
        }
        let stem = rd.stem(&nm("conv1.conv.weight"), &nm("conv1.bn"), (c0, 3, 2))?;
        let stem_a = rd.f32s(&nm("conv1.prelu.weight"), &[c0])?;
        let stem_a = rd.dev(&stem_a)?;
        let conv2 = dw(
            rd,
            &nm("conv2_dw.conv.weight"),
            &nm("conv2_dw.bn"),
            Some(&nm("conv2_dw.prelu.weight")),
            1,
            1,
        )?;
        let mut units = Vec::new();
        // (name, stride, residual, output side): side / 4, / 8, / 16
        let (s3, s4, s5) = (side / 4, side / 8, side / 16);
        let mut plan: Vec<(String, usize, bool, usize)> = vec![(nm("conv_23"), 2, false, s3)];
        for (group, gs) in [("conv_3", s3), ("conv_4", s4), ("conv_5", s5)] {
            if group == "conv_4" {
                plan.push((nm("conv_34"), 2, false, s4));
            }
            if group == "conv_5" {
                plan.push((nm("conv_45"), 2, false, s5));
            }
            let g = nm(group);
            let mut i = 0;
            while rd.has(&format!("{g}.model.{i}.conv.conv.weight")) {
                plan.push((format!("{g}.model.{i}"), 1, true, gs));
                i += 1;
            }
        }
        for (p, stride, res, side) in &plan {
            units.push(unit(rd, class, p, *stride, *res, *side)?);
        }
        let sep = pw(
            rd,
            class,
            &nm("conv_6_sep.conv.weight"),
            Some(&nm("conv_6_sep.bn")),
            Some(&nm("conv_6_sep.prelu.weight")),
        )?;
        let dw6 = dw(
            rd,
            &nm("conv_6_dw.conv.weight"),
            &nm("conv_6_dw.bn"),
            None,
            1,
            0,
        )?;
        // Linear(512 -> e) then BatchNorm1d(e): one GEMM, the norm in its rows
        let ls = shape(rd, &nm("linear.weight"))?;
        let (e, d) = (ls[0], ls[1]);
        let lw = rd.f32s(&nm("linear.weight"), &[e, d])?;
        let (sc, bi) = rd.bn(&nm("bn"), e)?;
        let mut fw = vec![0f32; pad8(e) * pad8(d)];
        for o in 0..e {
            for i in 0..d {
                fw[o * pad8(d) + i] = lw[o * d + i] * sc[o];
            }
        }
        let mut fb = bi;
        fb.resize(pad8(e), 0.0);
        let fc = Pw {
            w: rd.wdev(&fw, class, "minifasnet linear")?,
            b: rd.dev(&fb)?,
            alpha: None,
            cin: pad8(d),
            cout: pad8(e),
            k: 1,
        };
        let prob = if rd.has(&nm("prob.weight")) {
            Some(pw(rd, class, &nm("prob.weight"), None, None)?)
        } else {
            None
        };
        Ok(Self {
            class,
            stem_w: stem.w,
            stem_b: stem.b,
            stem_a,
            conv2,
            units,
            sep,
            dw6,
            fc,
            prob,
            side,
        })
    }

    /// The input side (80 for the anti-spoofing nets, 112 for MobileFaceNet).
    pub(super) fn side(&self) -> usize {
        self.side
    }

    /// The width of [`Self::forward_raw`]'s rows (the classes padded to 8,
    /// or the embedding).
    pub(super) fn out_width(&self) -> usize {
        self.prob.as_ref().map_or(self.fc.cout, |p| p.cout)
    }

    /// Logits [n][3] for `n` BGR u8 crops [n][80][80][3] (0-255, unnormalized).
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        crops: &CudaSlice<u8>,
        n: usize,
    ) -> Result<Vec<[f32; 3]>, GpuModelError> {
        let stem = PdFaceStem {
            mean: [0.0; 3],
            inv_std: [1.0; 3],
            perm: [0, 1, 2],
        };
        let out = self.forward_raw(exec, pool, crops, n, &stem)?;
        let w = self.out_width();
        let l = exec.to_host(&out)?;
        Ok((0..n)
            .map(|i| {
                let r = &l[i * w..];
                [r[0], r[1], r[2]]
            })
            .collect())
    }

    /// The last layer's rows, f32 [n][out_width] (the classifier's, or the
    /// embedding when there is none), for `n` u8 crops [n][side][side][3]
    /// read through `stem`.
    pub(super) fn forward_raw(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        crops: &CudaSlice<u8>,
        n: usize,
        stem: &PdFaceStem,
    ) -> Result<CudaSlice<f32>, GpuModelError> {
        let side = self.side;
        let cl = self.class;
        let alloc = |h: usize, c: usize| pool.take(exec, cl, n * h * h * c);
        let c0 = self.conv2.c;
        let mut h = side / 2;
        let mut x = alloc(h, c0)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::U8 {
                data: crops,
                n,
                h: side,
                w: side,
                pitch: side * 3,
            },
            3,
            FPlane::F32(&self.stem_w),
            c0,
            3,
            2,
            Some(&self.stem_b),
            FaceAct::Prelu,
            (x.m(), Nhwc::dense(n, h, h, c0)),
        );
        o.alpha = Some(&self.stem_a);
        o.pad = 1;
        exec.face_stem(o, stem)?;
        let mut y = alloc(h, c0)?;
        exec.face_dwconv(self.dwop(&self.conv2, x.p(), (n, h), y.m()))?;
        x = y;
        let mut c = c0;
        for u in &self.units {
            let ho = (h + 2 - 3) / u.dw.stride + 1;
            let mut a = alloc(h, u.conv.cout)?;
            exec.face_conv(self.pwop(&u.conv, x.p(), (n, h), a.m(), FaceAct::Prelu))?;
            let mut b = alloc(ho, u.dw.c)?;
            exec.face_dwconv(self.dwop(&u.dw, a.p(), (n, h), b.m()))?;
            let d = u.project.cout;
            let mut out = alloc(ho, d)?;
            match (&u.se, u.residual) {
                (None, res) => {
                    let mut o = self.pwop(&u.project, b.p(), (n, ho), out.m(), FaceAct::None);
                    if res {
                        o.res = Some((x.p(), Nhwc::dense(n, h, h, c), FaceRes::Strided(1)));
                    }
                    exec.face_conv(o)?;
                }
                (Some(se), _) => {
                    // project, squeeze, excite, then gate + residual
                    let mut pj = alloc(ho, d)?;
                    exec.face_conv(self.pwop(&u.project, b.p(), (n, ho), pj.m(), FaceAct::None))?;
                    let mut sq = pool.take(exec, cl, n * d)?;
                    let mut so = FaceConvOp::new(
                        cl,
                        FaceIn::Plane(pj.p(), Nhwc::dense(n, ho, ho, d)),
                        d,
                        FPlane::F32(&se.mean),
                        d,
                        ho,
                        1,
                        Some(&se.zero),
                        FaceAct::None,
                        (sq.m(), Nhwc::dense(n, 1, 1, d)),
                    );
                    so.pad = 0;
                    exec.face_dwconv(so)?;
                    let mut e1 = pool.take(exec, cl, n * se.fc1.cout)?;
                    exec.face_conv(self.pwop(&se.fc1, sq.p(), (n, 1), e1.m(), FaceAct::Relu))?;
                    let mut g = exec.alloc(n * d)?;
                    exec.face_conv(self.pwop(
                        &se.fc2,
                        e1.p(),
                        (n, 1),
                        FPlaneMut::F32(&mut g),
                        FaceAct::None,
                    ))?;
                    exec.face_se_gate(pj.p(), &g, x.p(), out.m(), (n, ho * ho, d))?;
                }
            }
            x = out;
            h = ho;
            c = d;
        }
        let mut s6 = alloc(h, self.sep.cout)?;
        exec.face_conv(self.pwop(&self.sep, x.p(), (n, h), s6.m(), FaceAct::Prelu))?;
        let mut v = pool.take(exec, cl, n * self.dw6.c)?;
        exec.face_dwconv(self.dwop(&self.dw6, s6.p(), (n, h), v.m()))?;
        let Some(prob) = &self.prob else {
            let mut emb = exec.alloc(n * self.fc.cout)?;
            exec.face_conv(self.pwop(
                &self.fc,
                v.p(),
                (n, 1),
                FPlaneMut::F32(&mut emb),
                FaceAct::None,
            ))?;
            return Ok(emb);
        };
        let mut emb = pool.take(exec, cl, n * self.fc.cout)?;
        exec.face_conv(self.pwop(&self.fc, v.p(), (n, 1), emb.m(), FaceAct::None))?;
        let mut logits = exec.alloc(n * prob.cout)?;
        exec.face_conv(self.pwop(
            prob,
            emb.p(),
            (n, 1),
            FPlaneMut::F32(&mut logits),
            FaceAct::None,
        ))?;
        Ok(logits)
    }

    fn pwop<'a>(
        &'a self,
        cv: &'a Pw,
        input: FPlane<'a>,
        (n, h): (usize, usize),
        out: FPlaneMut<'a>,
        act: FaceAct,
    ) -> FaceConvOp<'a> {
        let mut o = FaceConvOp::new(
            self.class,
            FaceIn::Plane(input, Nhwc::dense(n, h, h, cv.cin)),
            cv.cin,
            cv.w.p(),
            cv.cout,
            cv.k,
            1,
            Some(&cv.b),
            act,
            (out, Nhwc::dense(n, h, h, cv.cout)),
        );
        if let Some(a) = &cv.alpha {
            o.alpha = Some(a);
            o.act1 = FaceAct::Prelu;
        }
        o.pad = cv.k / 2;
        o
    }

    fn dwop<'a>(
        &'a self,
        d: &'a Dw,
        input: FPlane<'a>,
        (n, h): (usize, usize),
        out: FPlaneMut<'a>,
    ) -> FaceConvOp<'a> {
        let ho = (h + 2 * d.pad - d.k) / d.stride + 1;
        let mut o = FaceConvOp::new(
            self.class,
            FaceIn::Plane(input, Nhwc::dense(n, h, h, d.c)),
            d.c,
            FPlane::F32(&d.w),
            d.c,
            d.k,
            d.stride,
            Some(&d.b),
            if d.alpha.is_some() {
                FaceAct::Prelu
            } else {
                FaceAct::None
            },
            (out, Nhwc::dense(n, ho, ho, d.c)),
        );
        o.alpha = d.alpha.as_ref();
        o.pad = d.pad;
        o
    }
}
