//! PP-OCRv6 medium's text recognizer (PaddlePaddle, Apache-2.0; transformers
//! 5.24.1 names it pp_ocrv6_small_rec) - the MRZ read's line reader. A line
//! 48 pixels high: PP-LCNetV4 (rows 48 -> 3, columns / 4), a 3 x 2 average
//! pool (one row, a frame per 8 columns), then the SVTR neck - z = a 1 x 1
//! to 192 + BatchNorm + SiLU; h = another such 1 x 1; h += SiLU(BN(a
//! depthwise 1 x 7 of h)); two pre-LayerNorm transformer blocks over the
//! frames (8 heads of 24, q / v biases, SiLU MLP of 768); a final LayerNorm
//! plus z - and a Linear to 18,710 classes (CTC blank, the 18,708-character
//! dictionary, a space). No language model.
//!
//! On the device: the two 1 x 1s run as one conv (z lands in f32, h in the
//! class's storage through the split output), the depthwise lands its sum in
//! f32 - the frames' residual stream; the blocks run as the face ViT's do
//! (LayerNorms writing the GEMMs' storage, q / k / v / proj / fc2 in f32,
//! attention a line a group - on the exact f32 kernel in the f32 classes -
//! f32 adds). The logits stay on the device
//! for slot 1046: the CTC log-probabilities of the classes a caller decodes
//! over, each in the full softmax.
//!
//! The input: BGR, (x / 255 - 0.5) / 0.5, height 48.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;

use super::lcnet4::{IN_C, Lcnet4, PixelStem, REC_STAGES};
use super::load::Reader;
use super::ppocr_det::{host, upload};
use super::{Buf, ConvF32, DevPicture, GpuModelError, Pool};
use crate::gpu::{
    ConvGeom, FPlane, FPlaneMut, FaceAct, FaceClass, FaceConvOp, FaceIn, FaceRes, GpuExecutor,
    LayoutOp, Nhwc,
};

/// The line height the recognizer reads.
pub const REC_HEIGHT: usize = 48;
/// Pixels a CTC frame covers.
pub const REC_FRAME: usize = 8;
const BACK_C: usize = 768;
const HID: usize = 192;
const HEADS: usize = 8;
const LN_EPS: f32 = 1e-6;

struct Lin {
    w: Buf,
    b: Option<CudaSlice<f32>>,
    cin: usize,
    cout: usize,
}

struct Svtr {
    ln1: (CudaSlice<f32>, CudaSlice<f32>),
    q: Lin,
    k: Lin,
    v: Lin,
    proj: Lin,
    ln2: (CudaSlice<f32>, CudaSlice<f32>),
    fc1: Lin,
    fc2: Lin,
}

/// The recognizer's planes for the gates: logits [n][frames][classes], the
/// backbone's last stage (dense NHWC) and the neck's output [n][frames][192].
pub struct RecPlanes {
    pub logits: Vec<f32>,
    pub frames: usize,
    pub stage4: (Vec<f32>, [usize; 4]),
    pub neck: Vec<f32>,
}

pub struct TextRecognizer {
    exec: Arc<GpuExecutor>,
    class: FaceClass,
    stem: PixelStem,
    /// the dictionary (characters.txt): class i + 1 is its line i
    chars: std::collections::HashMap<char, u32>,
    backbone: Lcnet4,
    /// z and h's 1 x 1s side by side: [384][768], z first
    zh_w: Buf,
    zh_b: CudaSlice<f32>,
    dw: ConvF32,
    blocks: Vec<Svtr>,
    norm: (CudaSlice<f32>, CudaSlice<f32>),
    head: Lin,
    /// the head's classes (blank, the dictionary, a space)
    pub classes: usize,
    pub(super) pool: Arc<Pool>,
    /// device bytes the weights hold
    pub weight_bytes: u64,
}

fn lin(
    rd: &mut Reader<'_>,
    class: FaceClass,
    host: &[f32],
    b: Option<&[f32]>,
    (cin, cout): (usize, usize),
) -> Result<Lin, GpuModelError> {
    let b = match b {
        Some(v) => Some(rd.dev(v)?),
        None => None,
    };
    Ok(Lin {
        w: rd.wdev(host, class, "svtr linear")?,
        b,
        cin,
        cout,
    })
}

fn named(
    rd: &mut Reader<'_>,
    class: FaceClass,
    p: &str,
    (cin, cout): (usize, usize),
) -> Result<Lin, GpuModelError> {
    let w = rd.f32s(&format!("{p}.weight"), &[cout, cin])?;
    let b = rd.f32s(&format!("{p}.bias"), &[cout])?;
    lin(rd, class, &w, Some(&b), (cin, cout))
}

impl TextRecognizer {
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: FaceClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_faces() || !exec.has_ocr() {
            return Err(GpuModelError::Unsupported(
                "the kernel pack has no MRZ read ops (slots 1043-1047)".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("PP-OCRv6 rec weights: {e}")))?;
        let dict = std::fs::read_to_string(dir.join("characters.txt"))
            .map_err(|e| GpuModelError::Unsupported(format!("PP-OCRv6 rec dictionary: {e}")))?;
        let mut chars = std::collections::HashMap::new();
        for (i, line) in dict.lines().enumerate() {
            let mut it = line.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                chars.entry(c).or_insert(i as u32 + 1);
            }
        }
        let mut rd = Reader::new(&st, &exec, "PP-OCRv6 rec");
        let stem = PixelStem::new(&mut rd, [127.5; 3], [1.0 / 127.5; 3])?;
        rd.prefix = "model.backbone.encoder.".into();
        let backbone = Lcnet4::load(&mut rd, class, &REC_STAGES)?;
        rd.prefix = "head.encoder.".into();
        let cb = |rd: &Reader<'_>, i: usize| {
            rd.conv_host(
                &format!("conv_block.{i}.convolution.weight"),
                Some(&format!("conv_block.{i}.normalization")),
                None,
                (BACK_C, HID, 1),
            )
        };
        let (mut zw, mut zb) = cb(&rd, 0)?;
        let (hw, hb) = cb(&rd, 1)?;
        zw.extend(hw);
        zb.extend(hb);
        let zh_w = rd.wdev(&zw, class, "svtr z|h")?;
        let zh_b = rd.dev(&zb)?;
        let dw = rd.dwconv_rect(
            "conv_block.2.convolution.weight",
            Some("conv_block.2.normalization"),
            None,
            (HID, 1, 7, 1),
        )?;
        let mut blocks = Vec::new();
        let mut i = 0;
        while rd.has(&format!("svtr_block.{i}.layer_norm1.weight")) {
            let p = format!("svtr_block.{i}");
            let ln = |rd: &mut Reader<'_>,
                      n: &str|
             -> Result<(CudaSlice<f32>, CudaSlice<f32>), GpuModelError> {
                let w = rd.f32s(&format!("{p}.{n}.weight"), &[HID])?;
                let b = rd.f32s(&format!("{p}.{n}.bias"), &[HID])?;
                Ok((rd.dev(&w)?, rd.dev(&b)?))
            };
            let ln1 = ln(&mut rd, "layer_norm1")?;
            let ln2 = ln(&mut rd, "layer_norm2")?;
            // the fused qkv as three GEMMs (attention reads planes of its
            // own); k's bias slice is the zeros transformers keeps there
            let qkv = rd.f32s(&format!("{p}.self_attn.qkv.weight"), &[3 * HID, HID])?;
            let qb = rd.f32s(&format!("{p}.self_attn.qkv.bias"), &[3 * HID])?;
            let part = |rd: &mut Reader<'_>, j: usize| {
                let b = &qb[j * HID..(j + 1) * HID];
                let b = b.iter().any(|v| *v != 0.0).then_some(b);
                lin(
                    rd,
                    class,
                    &qkv[j * HID * HID..(j + 1) * HID * HID],
                    b,
                    (HID, HID),
                )
            };
            let (q, k, v) = (part(&mut rd, 0)?, part(&mut rd, 1)?, part(&mut rd, 2)?);
            let proj = named(
                &mut rd,
                class,
                &format!("{p}.self_attn.projection"),
                (HID, HID),
            )?;
            let fc1 = named(&mut rd, class, &format!("{p}.mlp.fc1"), (HID, 4 * HID))?;
            let fc2 = named(&mut rd, class, &format!("{p}.mlp.fc2"), (4 * HID, HID))?;
            blocks.push(Svtr {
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
            return Err(GpuModelError::MissingMeta(
                "PP-OCRv6 rec: no SVTR blocks".into(),
            ));
        }
        let nw = rd.f32s("norm.weight", &[HID])?;
        let nb = rd.f32s("norm.bias", &[HID])?;
        let norm = (rd.dev(&nw)?, rd.dev(&nb)?);
        rd.prefix = "head.".into();
        let classes = rd.shape("head.weight").first().copied().unwrap_or(0);
        if classes < 2 || classes % 2 != 0 {
            return Err(GpuModelError::Unsupported(format!(
                "PP-OCRv6 rec: {classes} classes"
            )));
        }
        let head = named(&mut rd, class, "head", (HID, classes))?;
        let weight_bytes = rd.bytes;
        if chars.len() + 2 > classes {
            return Err(GpuModelError::Unsupported(format!(
                "PP-OCRv6 rec: {} characters for {classes} classes",
                chars.len()
            )));
        }
        Ok(Self {
            exec,
            class,
            stem,
            chars,
            backbone,
            zh_w,
            zh_b,
            dw,
            blocks,
            norm,
            head,
            classes,
            pool: Arc::default(),
            weight_bytes,
        })
    }

    /// The class the net runs in.
    pub fn class(&self) -> FaceClass {
        self.class
    }

    /// The class of a dictionary character (blank is 0).
    pub fn class_of(&self, c: char) -> Option<u32> {
        self.chars.get(&c).copied()
    }

    /// The frames a line `w` pixels wide gives.
    pub fn frames(w: usize) -> usize {
        // the stem's two stride-2 convs (padded 1) round up, the pool down
        w.div_ceil(2).div_ceil(2) / 2
    }

    fn gemm(
        &self,
        l: &Lin,
        input: FPlane<'_>,
        rows: usize,
        out: FPlaneMut<'_>,
        act: FaceAct,
    ) -> Result<(), GpuModelError> {
        self.exec.face_conv(FaceConvOp::new(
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

    /// LayerNorm of `x` [rows][192] into the GEMMs' storage.
    fn ln_into(
        &self,
        x: &CudaSlice<f32>,
        ln: &(CudaSlice<f32>, CudaSlice<f32>),
        rows: usize,
        h: &mut Buf,
    ) -> Result<(), GpuModelError> {
        match h {
            Buf::H(b) => self
                .exec
                .layernorm_f16(x, &ln.0, &ln.1, b, rows, HID, LN_EPS)?,
            Buf::F(b) => self.exec.layernorm(x, &ln.0, &ln.1, b, rows, HID, LN_EPS)?,
        }
        Ok(())
    }

    /// The logits [n * frames][classes] (f32, on the device) for line planes
    /// [n][48][w][8]; `gate` keeps the backbone's last stage and the neck.
    fn run(
        &self,
        x: FPlane<'_>,
        (n, w): (usize, usize),
        gate: Option<&mut (Option<(Vec<f32>, [usize; 4])>, Vec<f32>)>,
    ) -> Result<(CudaSlice<f32>, usize), GpuModelError> {
        let exec = &*self.exec;
        let pool = &*self.pool;
        let cl = self.class;
        let t = Self::frames(w);
        if t == 0 {
            return Err(GpuModelError::Unsupported(format!(
                "a line {w} pixels wide"
            )));
        }
        let mut feats = self
            .backbone
            .forward(exec, pool, x, (n, REC_HEIGHT, w), &[3])?;
        let f = feats.pop().expect("the last stage");
        if f.h != 3 || f.w / 2 != t || f.c != BACK_C {
            return Err(GpuModelError::Unsupported(format!(
                "PP-OCRv6 rec: a last stage of {} x {} x {}",
                f.h, f.w, f.c
            )));
        }
        let mut gate = gate;
        if let Some(g) = gate.as_deref_mut() {
            g.0 = Some((host(exec, &f.x, n * f.h * f.w * f.c)?, [n, f.h, f.w, f.c]));
        }
        let rows = n * t;
        let mut pooled = pool.take(exec, cl, rows * BACK_C)?;
        exec.face_layout(
            LayoutOp::AvgPool {
                kh: 3,
                kw: 2,
                sh: 3,
                sw: 2,
            },
            BACK_C,
            (f.x.p(), Nhwc::dense(n, f.h, f.w, BACK_C)),
            (pooled.m(), Nhwc::dense(n, 1, t, BACK_C)),
        )?;
        drop(f);
        // z (f32) and h (the class's storage) from one conv
        let line = |c: usize| Nhwc::dense(n, 1, t, c);
        let mut z = exec.alloc(rows * HID)?;
        let mut hh = pool.take(exec, cl, rows * HID)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::Plane(pooled.p(), line(BACK_C)),
            BACK_C,
            self.zh_w.p(),
            2 * HID,
            1,
            1,
            Some(&self.zh_b),
            FaceAct::Silu,
            (FPlaneMut::F32(&mut z), line(HID)),
        );
        o.split = Some((HID, hh.m(), line(HID)));
        exec.face_conv(o)?;
        drop(pooled);
        // x = h + SiLU(BN(dw 1 x 7 of h)), in f32: the frames' residual stream
        let mut x = exec.alloc(rows * HID)?;
        let mut o = FaceConvOp::new(
            cl,
            FaceIn::Plane(hh.p(), line(HID)),
            HID,
            FPlane::F32(&self.dw.w),
            HID,
            7,
            1,
            Some(&self.dw.b),
            FaceAct::Silu,
            (FPlaneMut::F32(&mut x), line(HID)),
        );
        o.geom = Some(ConvGeom::centered(1, 7, 1, 1));
        o.res = Some((hh.p(), line(HID), FaceRes::Strided(1)));
        exec.face_dwconv(o)?;
        drop(hh);
        let hd = HID / HEADS;
        let scale = (hd as f32).powf(-0.5);
        let mut h = pool.take(exec, cl, rows * HID)?;
        let mut q = exec.alloc(rows * HID)?;
        let mut k = exec.alloc(rows * HID)?;
        let mut v = exec.alloc(rows * HID)?;
        let mut a = exec.alloc(rows * HID)?;
        let mut a16 = pool.take(exec, cl, rows * HID)?;
        let mut tt = exec.alloc(rows * HID)?;
        let mut m = pool.take(exec, cl, rows * 4 * HID)?;
        for b in &self.blocks {
            self.ln_into(&x, &b.ln1, rows, &mut h)?;
            self.gemm(&b.q, h.p(), rows, FPlaneMut::F32(&mut q), FaceAct::None)?;
            self.gemm(&b.k, h.p(), rows, FPlaneMut::F32(&mut k), FaceAct::None)?;
            self.gemm(&b.v, h.p(), rows, FPlaneMut::F32(&mut v), FaceAct::None)?;
            // the f32 classes hold the reference's f32 attention: the MMA
            // path's f16 q / k / v moved the probabilities by 1e-3
            if cl == FaceClass::F16 {
                exec.vision_attn_x(&q, &k, &v, &mut a, t, t, HEADS, hd, n, scale)?;
            } else {
                exec.vision_attn_x_f32(&q, &k, &v, &mut a, (t, t), (HEADS, hd), n, scale)?;
            }
            let ain = match &mut *a16 {
                Buf::H(b16) => {
                    exec.convert_f32_f16(&a, b16, rows * HID)?;
                    FPlane::F16(&*b16)
                }
                Buf::F(_) => FPlane::F32(&a),
            };
            self.gemm(&b.proj, ain, rows, FPlaneMut::F32(&mut tt), FaceAct::None)?;
            exec.add_at(&mut x, 0, &tt, 0, rows * HID)?;
            self.ln_into(&x, &b.ln2, rows, &mut h)?;
            self.gemm(&b.fc1, h.p(), rows, m.m(), FaceAct::Silu)?;
            self.gemm(&b.fc2, m.p(), rows, FPlaneMut::F32(&mut tt), FaceAct::None)?;
            exec.add_at(&mut x, 0, &tt, 0, rows * HID)?;
        }
        exec.layernorm(&x, &self.norm.0, &self.norm.1, &mut a, rows, HID, LN_EPS)?;
        exec.add_at(&mut a, 0, &z, 0, rows * HID)?;
        if let Some(g) = gate {
            g.1 = exec.to_host(&a)?;
        }
        let hin = match &mut *a16 {
            Buf::H(b16) => {
                exec.convert_f32_f16(&a, b16, rows * HID)?;
                FPlane::F16(&*b16)
            }
            Buf::F(_) => FPlane::F32(&a),
        };
        let mut logits = exec.alloc(rows * self.classes)?;
        self.gemm(
            &self.head,
            hin,
            rows,
            FPlaneMut::F32(&mut logits),
            FaceAct::None,
        )?;
        Ok((logits, t))
    }

    /// The gates' entry: normalized lines [n][48][w][3] (f32, the model's
    /// channel order) -> the logits, the last stage and the neck.
    pub fn planes(&self, x: &[f32], (n, w): (usize, usize)) -> Result<RecPlanes, GpuModelError> {
        let buf = upload(&self.exec, self.class, x, n * REC_HEIGHT * w)?;
        let mut gate = (None, Vec::new());
        let (logits, frames) = self.run(buf.p(), (n, w), Some(&mut gate))?;
        let (stage4, neck) = gate;
        Ok(RecPlanes {
            logits: self.exec.to_host(&logits)?,
            frames,
            stage4: stage4.expect("the gate's stage"),
            neck,
        })
    }

    /// CTC log-probabilities [n][frames][idx.len()] of the classes `idx`
    /// (each in the full softmax) for the lines that forward affine maps `m`
    /// (OpenCV's warpAffine, INTER_LINEAR, zero border) take out of `pic`
    /// onto 48 x `w` each.
    pub fn read_lines(
        &self,
        pic: &DevPicture,
        m: &[[f64; 6]],
        w: usize,
        idx: &[u32],
    ) -> Result<(Vec<f32>, usize), GpuModelError> {
        let n = m.len();
        if n == 0 || idx.is_empty() || idx.iter().any(|&i| i as usize >= self.classes) {
            return Err(GpuModelError::Unsupported("lines or CTC classes".into()));
        }
        let exec = &*self.exec;
        let flat: Vec<f64> = m.iter().flatten().copied().collect();
        let dm = exec
            .stream
            .clone_htod(&flat)
            .map_err(|e| GpuModelError::Unsupported(format!("upload: {e}")))?;
        let img_of = exec.to_device_u32(&vec![0u32; n])?;
        let mut lines = exec.alloc_u8(n * REC_HEIGHT * w * 3)?;
        exec.face_warp(
            &pic.data,
            pic.geom(),
            1,
            &dm,
            &img_of,
            n,
            &mut lines,
            (w, REC_HEIGHT, true),
        )?;
        let mut x = self
            .pool
            .take(exec, self.class, n * REC_HEIGHT * w * IN_C)?;
        self.stem
            .run(exec, self.class, &lines, (n, REC_HEIGHT, w), x.m())?;
        let (logits, t) = self.run(x.p(), (n, w), None)?;
        drop(x);
        let di = exec.to_device_u32(idx)?;
        let mut out = exec.alloc(n * t * idx.len())?;
        exec.ctc_subset(&logits, (n * t, self.classes, self.classes), &di, &mut out)?;
        Ok((exec.to_host(&out)?, t))
    }

    /// CTC log-probabilities [n][frames][idx.len()] of the classes `idx`
    /// (each in the full softmax) for normalized lines [n][48][w][3].
    pub fn log_probs(
        &self,
        x: &[f32],
        (n, w): (usize, usize),
        idx: &[u32],
    ) -> Result<(Vec<f32>, usize), GpuModelError> {
        if idx.is_empty() || idx.iter().any(|&i| i as usize >= self.classes) {
            return Err(GpuModelError::Unsupported("CTC classes".into()));
        }
        let buf = upload(&self.exec, self.class, x, n * REC_HEIGHT * w)?;
        let (logits, t) = self.run(buf.p(), (n, w), None)?;
        let di = self.exec.to_device_u32(idx)?;
        let mut out = self.exec.alloc(n * t * idx.len())?;
        self.exec
            .ctc_subset(&logits, (n * t, self.classes, self.classes), &di, &mut out)?;
        Ok((self.exec.to_host(&out)?, t))
    }
}
