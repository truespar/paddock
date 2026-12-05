//! Checkpoint -> device planes for the face networks. The cuts are F32
//! PyTorch state dicts (our safetensors copies of the upstream files, or the
//! upstream safetensors as shipped), every conv with its BatchNorm (eval
//! statistics, eps 1e-5 unless the net's own code sets another) beside it. A BatchNorm that FOLLOWS a conv folds in
//! here, `w' = w * g / sqrt(var + eps)`, `b' = beta - mean * g / sqrt(...)`
//! (plus the conv's own bias through the same scale), in f32 before the one
//! round to f16 - so the fold is never a second rounding. Conv weights
//! `[out][in][ky][kx]` are re-laid `[out][ky][kx][in]`, the implicit GEMM's
//! K order.

use cudarc::driver::CudaSlice;
use half::f16;
use paddock_models::safetensors::{StDtype, TensorSource};

use super::{Buf, Conv, ConvF32, GpuModelError};
use crate::gpu::{FaceClass, GpuExecutor};

pub(super) const BN_EPS: f32 = 1e-5;

pub(super) struct Reader<'a> {
    pub(super) st: &'a dyn TensorSource,
    pub(super) exec: &'a GpuExecutor,
    pub(super) what: &'static str,
    pub(super) bytes: u64,
    /// the eps of the BatchNorms the next loads fold (most nets 1e-5;
    /// some MobileNet ports train theirs at 1e-3)
    pub(super) eps: f32,
    /// prepended to every name the next loads read (a backbone nested in a
    /// bigger net's state dict)
    pub(super) prefix: String,
}

impl<'a> Reader<'a> {
    pub(super) fn new(st: &'a dyn TensorSource, exec: &'a GpuExecutor, what: &'static str) -> Self {
        Self {
            st,
            exec,
            what,
            bytes: 0,
            eps: BN_EPS,
            prefix: String::new(),
        }
    }
}

impl Reader<'_> {
    fn full(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.st.tensor(&self.full(name)).is_some()
    }

    /// A tensor's shape (empty when absent).
    pub(super) fn shape(&self, name: &str) -> Vec<usize> {
        self.st
            .tensor(&self.full(name))
            .map(|(t, _)| t.shape.clone())
            .unwrap_or_default()
    }

    /// A tensor's f32 values, its shape checked exactly.
    pub(super) fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, GpuModelError> {
        let (t, b) = self
            .st
            .tensor(&self.full(name))
            .ok_or_else(|| GpuModelError::MissingMeta(format!("{} tensor {name}", self.what)))?;
        if t.dtype != StDtype::F32 || t.shape != shape {
            return Err(GpuModelError::Unsupported(format!(
                "{} {name}: {:?} {:?} (want F32 {shape:?})",
                self.what, t.dtype, t.shape
            )));
        }
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub(super) fn dev(&mut self, host: &[f32]) -> Result<CudaSlice<f32>, GpuModelError> {
        self.bytes += (host.len() * 4) as u64;
        Ok(self.exec.to_device(host)?)
    }

    pub(super) fn dev16(
        &mut self,
        host: &[f32],
        what: &str,
    ) -> Result<CudaSlice<f16>, GpuModelError> {
        self.bytes += (host.len() * 2) as u64;
        Ok(self.exec.to_device_f16(host, what)?)
    }

    /// `<bn>`'s eval-mode affine: (scale, bias) with y = scale * x + bias.
    pub(super) fn bn(&self, bn: &str, c: usize) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
        let mean = self.f32s(&format!("{bn}.running_mean"), &[c])?;
        let var = self.f32s(&format!("{bn}.running_var"), &[c])?;
        // affine=False norms (IResNet's last BatchNorm1d) carry no weight / bias
        let g = if self.has(&format!("{bn}.weight")) {
            self.f32s(&format!("{bn}.weight"), &[c])?
        } else {
            vec![1.0; c]
        };
        let beta = if self.has(&format!("{bn}.bias")) {
            self.f32s(&format!("{bn}.bias"), &[c])?
        } else {
            vec![0.0; c]
        };
        let scale: Vec<f32> = (0..c).map(|i| g[i] / (var[i] + self.eps).sqrt()).collect();
        let bias = (0..c).map(|i| beta[i] - mean[i] * scale[i]).collect();
        Ok((scale, bias))
    }

    /// A conv's weight `[cout][cin][k][k]` with the following BatchNorm `bn`
    /// and / or its own `bias` folded, as f32 `[cout][k][k][cin]` + bias.
    pub(super) fn conv_host(
        &self,
        weight: &str,
        bn: Option<&str>,
        bias: Option<&str>,
        (cin, cout, k): (usize, usize, usize),
    ) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
        self.conv_host_rect(weight, bn, bias, (cin, cout, k, k))
    }

    /// [`Self::conv_host`] for a kh x kw kernel: f32 `[cout][kh][kw][cin]`.
    pub(super) fn conv_host_rect(
        &self,
        weight: &str,
        bn: Option<&str>,
        bias: Option<&str>,
        (cin, cout, kh, kw): (usize, usize, usize, usize),
    ) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
        let kk = kh * kw;
        let w = self.f32s(weight, &[cout, cin, kh, kw])?;
        let (scale, mut b) = match bn {
            Some(p) => self.bn(p, cout)?,
            None => (vec![1.0; cout], vec![0.0; cout]),
        };
        if let Some(name) = bias {
            let cb = self.f32s(name, &[cout])?;
            for o in 0..cout {
                b[o] += cb[o] * scale[o];
            }
        }
        let mut out = vec![0f32; cout * kk * cin];
        for o in 0..cout {
            for c in 0..cin {
                for t in 0..kk {
                    out[(o * kk + t) * cin + c] = w[(o * cin + c) * kk + t] * scale[o];
                }
            }
        }
        Ok((out, b))
    }

    /// Host weights onto the device in `class`'s storage.
    pub(super) fn wdev(
        &mut self,
        host: &[f32],
        class: FaceClass,
        what: &str,
    ) -> Result<Buf, GpuModelError> {
        Ok(if class.wide() {
            Buf::F(self.dev(host)?)
        } else {
            Buf::H(self.dev16(host, what)?)
        })
    }

    /// An implicit-GEMM conv in `class`.
    pub(super) fn conv(
        &mut self,
        class: FaceClass,
        weight: &str,
        bn: Option<&str>,
        bias: Option<&str>,
        (cin, cout, k, stride): (usize, usize, usize, usize),
    ) -> Result<Conv, GpuModelError> {
        let (w, b) = self.conv_host(weight, bn, bias, (cin, cout, k))?;
        Ok(Conv {
            w: self.wdev(&w, class, weight)?,
            b: self.dev(&b)?,
            cout,
            stride,
        })
    }

    /// A depthwise conv: f32 `[c][k * k]`, BatchNorm folded.
    pub(super) fn dwconv(
        &mut self,
        weight: &str,
        bn: &str,
        (c, k, stride): (usize, usize, usize),
    ) -> Result<ConvF32, GpuModelError> {
        let w = self.f32s(weight, &[c, 1, k, k])?;
        let (scale, b) = self.bn(bn, c)?;
        let w: Vec<f32> = (0..c * k * k).map(|i| w[i] * scale[i / (k * k)]).collect();
        Ok(ConvF32 {
            w: self.dev(&w)?,
            b: self.dev(&b)?,
            cin: c,
            stride,
        })
    }

    /// A depthwise conv with its own bias and no BatchNorm (a
    /// reparameterized MobileOne block): f32 `[c][k * k]`.
    pub(super) fn dwconv_bias(
        &mut self,
        weight: &str,
        bias: &str,
        (c, k, stride): (usize, usize, usize),
    ) -> Result<ConvF32, GpuModelError> {
        let w = self.f32s(weight, &[c, 1, k, k])?;
        let b = self.f32s(bias, &[c])?;
        Ok(ConvF32 {
            w: self.dev(&w)?,
            b: self.dev(&b)?,
            cin: c,
            stride,
        })
    }

    /// A depthwise kh x kw conv with a BatchNorm and / or its own bias:
    /// f32 `[c][kh * kw]`.
    pub(super) fn dwconv_rect(
        &mut self,
        weight: &str,
        bn: Option<&str>,
        bias: Option<&str>,
        (c, kh, kw, stride): (usize, usize, usize, usize),
    ) -> Result<ConvF32, GpuModelError> {
        let kk = kh * kw;
        let w = self.f32s(weight, &[c, 1, kh, kw])?;
        let (scale, mut b) = match bn {
            Some(p) => self.bn(p, c)?,
            None => (vec![1.0; c], vec![0.0; c]),
        };
        if let Some(name) = bias {
            let cb = self.f32s(name, &[c])?;
            for i in 0..c {
                b[i] += cb[i] * scale[i];
            }
        }
        let w: Vec<f32> = (0..c * kk).map(|i| w[i] * scale[i / kk]).collect();
        Ok(ConvF32 {
            w: self.dev(&w)?,
            b: self.dev(&b)?,
            cin: c,
            stride,
        })
    }

    /// A 3-channel stem: f32 `[cout][k][k][3]`, BatchNorm folded.
    pub(super) fn stem(
        &mut self,
        weight: &str,
        bn: &str,
        (cout, k, stride): (usize, usize, usize),
    ) -> Result<ConvF32, GpuModelError> {
        self.stem_with(weight, Some(bn), None, (cout, k, stride))
    }

    /// A 3-channel stem with a BatchNorm and / or its own bias.
    pub(super) fn stem_with(
        &mut self,
        weight: &str,
        bn: Option<&str>,
        bias: Option<&str>,
        (cout, k, stride): (usize, usize, usize),
    ) -> Result<ConvF32, GpuModelError> {
        let (w, b) = self.conv_host(weight, bn, bias, (3, cout, k))?;
        Ok(ConvF32 {
            w: self.dev(&w)?,
            b: self.dev(&b)?,
            cin: 3,
            stride,
        })
    }
}
