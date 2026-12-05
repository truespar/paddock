//! ViT face recognizers - InsightFace's arcface_torch VisionTransformer as
//! ByteDance's LVFace (ICCV 2025) ships it: 112 x 112 RGB read as
//! (x - 127.5) / 127.5, a 9 x 9 / 9 patch embedding (the top-left 108 x 108:
//! 12 x 12 = 144 tokens) plus a learned position table, pre-norm blocks
//! (LayerNorm -> attention with a bias-free qkv, 8 heads, f32 softmax ->
//! proj; LayerNorm -> Linear + ReLU6 + Linear), a final LayerNorm, then the
//! flattened tokens through Linear -> BatchNorm1d -> Linear -> BatchNorm1d
//! (eps 2e-5) to the 512-d embedding.
//!
//! On the device: the residual stream stays f32 [faces * 144][d]; each
//! block's LayerNorms write f16 for the f16-class GEMMs (the faces conv over a
//! 1 x 1 "image" a token), q / k / v / proj / fc2 write f32, attention runs on
//! f32 planes as the reference does (`vision_attn_x`, a face a group), the
//! residual adds are f32. The patch embedding is a 1 x 1 stem (the
//! normalization, 3 channels padded to 8) and then the implicit-GEMM conv at
//! 9 / 9 in the F32 class; the head's flatten (K = 144 * d) runs in the F32
//! class, each BatchNorm folded into its Linear.

use cudarc::driver::CudaSlice;

use super::load::Reader;
use super::{Buf, GpuModelError, Pool};
use crate::gpu::{
    FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, GpuExecutor, Nhwc, PdFaceStem,
};

const SIDE: usize = 112;
const PATCH: usize = 9;
const GRID: usize = SIDE / PATCH;
const TOKENS: usize = GRID * GRID;
const HEADS: usize = 8;
const LN_EPS: f32 = 1e-5;
const HEAD_BN_EPS: f32 = 2e-5;

struct Lin {
    w: Buf,
    b: Option<CudaSlice<f32>>,
    cin: usize,
    cout: usize,
}

struct Block {
    ln1: (CudaSlice<f32>, CudaSlice<f32>),
    q: Lin,
    k: Lin,
    v: Lin,
    proj: Lin,
    ln2: (CudaSlice<f32>, CudaSlice<f32>),
    fc1: Lin,
    fc2: Lin,
}

pub(super) struct Vit {
    class: FaceClass,
    d: usize,
    /// the 1 x 1 stem: identity over the 3 channels, 8 out
    norm_w: CudaSlice<f32>,
    norm_b: CudaSlice<f32>,
    /// the patch embedding, f32 [d][9][9][8]
    patch_w: CudaSlice<f32>,
    patch_b: CudaSlice<f32>,
    pos: CudaSlice<f32>,
    blocks: Vec<Block>,
    ln: (CudaSlice<f32>, CudaSlice<f32>),
    /// Linear(144 d -> d) + BN, Linear(d -> 512) + BN, folded, F32 class
    head1: (CudaSlice<f32>, CudaSlice<f32>),
    head2: (CudaSlice<f32>, CudaSlice<f32>),
    out: usize,
}

fn shape(rd: &Reader<'_>, name: &str) -> Result<Vec<usize>, GpuModelError> {
    rd.st
        .tensor(name)
        .map(|(t, _)| t.shape.clone())
        .ok_or_else(|| GpuModelError::MissingMeta(format!("{} tensor {name}", rd.what)))
}

/// BatchNorm1d's affine at its own eps.
fn bn(rd: &Reader<'_>, p: &str, c: usize, eps: f32) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
    let g = rd.f32s(&format!("{p}.weight"), &[c])?;
    let b = rd.f32s(&format!("{p}.bias"), &[c])?;
    let m = rd.f32s(&format!("{p}.running_mean"), &[c])?;
    let v = rd.f32s(&format!("{p}.running_var"), &[c])?;
    let s: Vec<f32> = (0..c).map(|i| g[i] / (v[i] + eps).sqrt()).collect();
    let t = (0..c).map(|i| b[i] - m[i] * s[i]).collect();
    Ok((s, t))
}

fn lin(
    rd: &mut Reader<'_>,
    class: FaceClass,
    w: &str,
    b: Option<&str>,
) -> Result<Lin, GpuModelError> {
    let s = shape(rd, w)?;
    let (cout, cin) = (s[0], s[1]);
    let raw = rd.f32s(w, &[cout, cin])?;
    let bias = match b {
        Some(n) => {
            let v = rd.f32s(n, &[cout])?;
            Some(rd.dev(&v)?)
        }
        None => None,
    };
    Ok(Lin {
        w: rd.wdev(&raw, class, w)?,
        b: bias,
        cin,
        cout,
    })
}

impl Vit {
    pub(super) fn load(rd: &mut Reader<'_>, class: FaceClass) -> Result<Self, GpuModelError> {
        let ps = shape(rd, "pos_embed")?;
        let d = ps[2];
        if ps != [1, TOKENS, d] || d % (8 * HEADS) != 0 {
            return Err(GpuModelError::Unsupported(format!(
                "{}: pos_embed {ps:?}",
                rd.what
            )));
        }
        // the stem's identity: channel c out = pixel channel c, 3 of 8
        let mut nw = vec![0f32; 8 * 3];
        for c in 0..3 {
            nw[c * 3 + c] = 1.0;
        }
        let norm_w = rd.dev(&nw)?;
        let norm_b = rd.dev(&[0f32; 8])?;
        let pw = rd.f32s("patch_embed.proj.weight", &[d, 3, PATCH, PATCH])?;
        let mut pr = vec![0f32; d * PATCH * PATCH * 8];
        for o in 0..d {
            for c in 0..3 {
                for t in 0..PATCH * PATCH {
                    pr[(o * PATCH * PATCH + t) * 8 + c] = pw[(o * 3 + c) * PATCH * PATCH + t];
                }
            }
        }
        let patch_w = rd.dev(&pr)?;
        let pb = rd.f32s("patch_embed.proj.bias", &[d])?;
        let patch_b = rd.dev(&pb)?;
        let pos = rd.f32s("pos_embed", &[1, TOKENS, d])?;
        let pos = rd.dev(&pos)?;
        let mut blocks = Vec::new();
        let mut i = 0;
        while rd.has(&format!("blocks.{i}.norm1.weight")) {
            let p = format!("blocks.{i}");
            let ln = |rd: &mut Reader<'_>,
                      n: &str|
             -> Result<(CudaSlice<f32>, CudaSlice<f32>), GpuModelError> {
                let w = rd.f32s(&format!("{p}.{n}.weight"), &[d])?;
                let b = rd.f32s(&format!("{p}.{n}.bias"), &[d])?;
                Ok((rd.dev(&w)?, rd.dev(&b)?))
            };
            let ln1 = ln(rd, "norm1")?;
            let ln2 = ln(rd, "norm2")?;
            // the fused qkv split into three GEMMs: attention reads q, k and
            // v as planes of their own
            let qkv = rd.f32s(&format!("{p}.attn.qkv.weight"), &[3 * d, d])?;
            let part = |rd: &mut Reader<'_>, j: usize| -> Result<Lin, GpuModelError> {
                Ok(Lin {
                    w: rd.wdev(&qkv[j * d * d..(j + 1) * d * d], class, "vit qkv")?,
                    b: None,
                    cin: d,
                    cout: d,
                })
            };
            let (q, k, v) = (part(rd, 0)?, part(rd, 1)?, part(rd, 2)?);
            let proj = lin(
                rd,
                class,
                &format!("{p}.attn.proj.weight"),
                Some(&format!("{p}.attn.proj.bias")),
            )?;
            let fc1 = lin(
                rd,
                class,
                &format!("{p}.mlp.fc1.weight"),
                Some(&format!("{p}.mlp.fc1.bias")),
            )?;
            let fc2 = lin(
                rd,
                class,
                &format!("{p}.mlp.fc2.weight"),
                Some(&format!("{p}.mlp.fc2.bias")),
            )?;
            blocks.push(Block {
                ln1,
                q,
                k,
                v,
                proj,
                ln2,
                fc1,
                fc2,
            });
            i += 1;
        }
        if blocks.is_empty() {
            return Err(GpuModelError::MissingMeta(format!(
                "{}: no blocks",
                rd.what
            )));
        }
        let lw = rd.f32s("norm.weight", &[d])?;
        let lb = rd.f32s("norm.bias", &[d])?;
        let ln = (rd.dev(&lw)?, rd.dev(&lb)?);
        // the head: Linear(144 d -> d) + BN1d, Linear(d -> e) + BN1d
        let k1 = TOKENS * d;
        let w1 = rd.f32s("feature.0.weight", &[d, k1])?;
        let (s1, t1) = bn(rd, "feature.1", d, HEAD_BN_EPS)?;
        let e = shape(rd, "feature.2.weight")?[0];
        let w2 = rd.f32s("feature.2.weight", &[e, d])?;
        let (s2, t2) = bn(rd, "feature.3", e, HEAD_BN_EPS)?;
        let f1: Vec<f32> = w1.iter().enumerate().map(|(i, v)| v * s1[i / k1]).collect();
        let f2: Vec<f32> = w2.iter().enumerate().map(|(i, v)| v * s2[i / d]).collect();
        let head1 = (rd.dev(&f1)?, rd.dev(&t1)?);
        let head2 = (rd.dev(&f2)?, rd.dev(&t2)?);
        Ok(Self {
            class,
            d,
            norm_w,
            norm_b,
            patch_w,
            patch_b,
            pos,
            blocks,
            ln,
            head1,
            head2,
            out: e,
        })
    }

    /// The embedding width.
    pub(super) fn out(&self) -> usize {
        self.out
    }

    fn gemm(
        &self,
        exec: &GpuExecutor,
        l: &Lin,
        input: FPlane<'_>,
        rows: usize,
        out: FPlaneMut<'_>,
        act: FaceAct,
    ) -> Result<(), GpuModelError> {
        exec.face_conv(FaceConvOp::new(
            self.class,
            FaceIn::Plane(input, Nhwc::dense(rows, 1, 1, l.cin)),
            l.cin,
            l.w.p(),
            l.cout,
            1,
            1,
            l.b.as_ref(),
            act,
            (out, Nhwc::dense(rows, 1, 1, l.cout)),
        ))?;
        Ok(())
    }

    /// Embeddings [n][512] (f32) for `n` aligned RGB u8 crops [n][112][112][3]
    /// - to unit length when `unit`.
    pub(super) fn forward(
        &self,
        exec: &GpuExecutor,
        pool: &Pool,
        crops: &CudaSlice<u8>,
        n: usize,
        emb: &mut CudaSlice<f32>,
        unit: bool,
    ) -> Result<(), GpuModelError> {
        let d = self.d;
        let rows = n * TOKENS;
        // the normalization as a 1 x 1 stem, 3 channels padded to 8
        let mut px = pool.take(exec, FaceClass::F32, n * SIDE * SIDE * 8)?;
        let mut o = FaceConvOp::new(
            FaceClass::F32,
            FaceIn::U8 {
                data: crops,
                n,
                h: SIDE,
                w: SIDE,
                pitch: SIDE * 3,
            },
            3,
            FPlane::F32(&self.norm_w),
            8,
            1,
            1,
            Some(&self.norm_b),
            FaceAct::None,
            (px.m(), Nhwc::dense(n, SIDE, SIDE, 8)),
        );
        o.pad = 0;
        exec.face_stem(
            o,
            &PdFaceStem {
                mean: [127.5; 3],
                inv_std: [1.0 / 127.5; 3],
                perm: [0, 1, 2],
            },
        )?;
        // the patch embedding: 9 x 9 / 9, no padding (the last 4 rows and
        // columns are never read)
        let mut x = exec.alloc(rows * d)?;
        let mut o = FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(px.p(), Nhwc::dense(n, SIDE, SIDE, 8)),
            8,
            FPlane::F32(&self.patch_w),
            d,
            PATCH,
            PATCH,
            Some(&self.patch_b),
            FaceAct::None,
            (FPlaneMut::F32(&mut x), Nhwc::dense(n, GRID, GRID, d)),
        );
        o.pad = 0;
        exec.face_conv(o)?;
        drop(px);
        exec.add_rows_bcast(&mut x, &self.pos, rows, TOKENS, d)?;
        let hd = d / HEADS;
        let scale = (hd as f32).powf(-0.5);
        let mut h = exec.alloc_f16(rows * d)?;
        let mut q = exec.alloc(rows * d)?;
        let mut k = exec.alloc(rows * d)?;
        let mut v = exec.alloc(rows * d)?;
        let mut a = exec.alloc(rows * d)?;
        let mut a16 = exec.alloc_f16(rows * d)?;
        let mut t = exec.alloc(rows * d)?;
        let mut m = exec.alloc_f16(rows * self.blocks[0].fc1.cout)?;
        for b in &self.blocks {
            exec.layernorm_f16(&x, &b.ln1.0, &b.ln1.1, &mut h, rows, d, LN_EPS)?;
            self.gemm(
                exec,
                &b.q,
                FPlane::F16(&h),
                rows,
                FPlaneMut::F32(&mut q),
                FaceAct::None,
            )?;
            self.gemm(
                exec,
                &b.k,
                FPlane::F16(&h),
                rows,
                FPlaneMut::F32(&mut k),
                FaceAct::None,
            )?;
            self.gemm(
                exec,
                &b.v,
                FPlane::F16(&h),
                rows,
                FPlaneMut::F32(&mut v),
                FaceAct::None,
            )?;
            exec.vision_attn_x(&q, &k, &v, &mut a, TOKENS, TOKENS, HEADS, hd, n, scale)?;
            exec.convert_f32_f16(&a, &mut a16, rows * d)?;
            self.gemm(
                exec,
                &b.proj,
                FPlane::F16(&a16),
                rows,
                FPlaneMut::F32(&mut t),
                FaceAct::None,
            )?;
            exec.add_at(&mut x, 0, &t, 0, rows * d)?;
            exec.layernorm_f16(&x, &b.ln2.0, &b.ln2.1, &mut h, rows, d, LN_EPS)?;
            self.gemm(
                exec,
                &b.fc1,
                FPlane::F16(&h),
                rows,
                FPlaneMut::F16(&mut m),
                FaceAct::Relu6,
            )?;
            self.gemm(
                exec,
                &b.fc2,
                FPlane::F16(&m),
                rows,
                FPlaneMut::F32(&mut t),
                FaceAct::None,
            )?;
            exec.add_at(&mut x, 0, &t, 0, rows * d)?;
        }
        exec.layernorm(&x, &self.ln.0, &self.ln.1, &mut a, rows, d, LN_EPS)?;
        // the flattened tokens through the folded head, F32 class
        let mut f = exec.alloc(n * d)?;
        exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&a), Nhwc::dense(n, 1, 1, TOKENS * d)),
            TOKENS * d,
            FPlane::F32(&self.head1.0),
            d,
            1,
            1,
            Some(&self.head1.1),
            FaceAct::None,
            (FPlaneMut::F32(&mut f), Nhwc::dense(n, 1, 1, d)),
        ))?;
        exec.face_conv(FaceConvOp::new(
            FaceClass::F32,
            FaceIn::Plane(FPlane::F32(&f), Nhwc::dense(n, 1, 1, d)),
            d,
            FPlane::F32(&self.head2.0),
            self.out,
            1,
            1,
            Some(&self.head2.1),
            FaceAct::None,
            (FPlaneMut::F32(emb), Nhwc::dense(n, 1, 1, self.out)),
        ))?;
        if unit {
            exec.face_l2norm(emb, n, self.out)?;
        }
        Ok(())
    }
}
