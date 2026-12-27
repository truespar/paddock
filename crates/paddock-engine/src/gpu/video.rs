//! Video decode on the GPU's own video engine (NVDEC), through the driver's
//! libnvcuvid: its parser splits an H.264 / H.265 Annex-B elementary stream
//! into pictures, the decoder writes NV12 surfaces, and slot 1034 turns each
//! displayed one into interleaved RGB in device memory - a camera frame that
//! never visits the host. A video a model reads takes the reference path
//! instead ([`ColorPath::Reference`], slot 1098): the frames its processor's
//! own loader would have produced.
//!
//! libnvcuvid ships with the display driver (not the CUDA toolkit), so it is
//! opened at run time; the structures below are the Video Codec SDK's
//! `cuviddec.h` / `nvcuvid.h` layouts (stable across SDK 11-13). Only the
//! fields this file sets or reads are named; every other byte stays zero.
//! 8-bit 4:2:0 only (what cameras send); 10-bit or 4:4:4 streams are refused.

use std::ffi::{c_int, c_uint, c_ulong, c_void};
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaSlice, DevicePtrMut};
use paddock_kernels::abi::PdVideoColor;

use super::error::{GpuError, check, drv};
use super::{GpuExecutor, Stream};

/// The codecs served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
}

impl Codec {
    fn cuvid(self) -> c_int {
        match self {
            Codec::H264 => 4,
            Codec::Hevc => 8,
        }
    }
}

// cudaVideoChromaFormat_420, cudaVideoSurfaceFormat_NV12,
// cudaVideoDeinterlaceMode_{Weave,Adaptive}, cudaVideoCreate_PreferCUVID
const CHROMA_420: c_int = 1;
const SURFACE_NV12: c_int = 0;
const DEINT_WEAVE: c_int = 0;
const DEINT_ADAPTIVE: c_int = 2;
const CREATE_PREFER_CUVID: c_ulong = 4;
// CUVIDSOURCEDATAPACKET flags
const PKT_ENDOFSTREAM: c_ulong = 0x01;
const PKT_TIMESTAMP: c_ulong = 0x02;
const PKT_ENDOFPICTURE: c_ulong = 0x08;

/// CUVIDEOFORMAT, as the sequence callback receives it.
#[repr(C)]
struct VideoFormat {
    codec: c_int,
    frame_rate: [c_uint; 2],
    progressive_sequence: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    min_num_decode_surfaces: u8,
    coded_width: c_uint,
    coded_height: c_uint,
    /// left, top, right, bottom
    display_area: [c_int; 4],
    chroma_format: c_int,
    bitrate: c_uint,
    display_aspect_ratio: [c_int; 2],
    /// video_format:3 | video_full_range_flag:1 | reserved:4, then
    /// color_primaries, transfer_characteristics, matrix_coefficients
    video_signal: [u8; 4],
    seqhdr_data_length: c_uint,
}

/// CUVIDDECODECREATEINFO.
#[repr(C)]
struct CreateInfo {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec: c_int,
    chroma_format: c_int,
    creation_flags: c_ulong,
    bit_depth_minus8: c_ulong,
    intra_decode_only: c_ulong,
    max_width: c_ulong,
    max_height: c_ulong,
    reserved1: c_ulong,
    /// left, top, right, bottom
    display_area: [i16; 4],
    output_format: c_int,
    deinterlace_mode: c_int,
    target_width: c_ulong,
    target_height: c_ulong,
    num_output_surfaces: c_ulong,
    vid_lock: *mut c_void,
    target_rect: [i16; 4],
    enable_histogram: c_ulong,
    reserved2: [c_ulong; 4],
}

/// CUVIDDECODECAPS.
#[repr(C)]
struct DecodeCaps {
    codec: c_int,
    chroma_format: c_int,
    bit_depth_minus8: c_uint,
    reserved1: [c_uint; 3],
    is_supported: u8,
    num_nvdecs: u8,
    output_format_mask: u16,
    max_width: c_uint,
    max_height: c_uint,
    max_mb_count: c_uint,
    min_width: u16,
    min_height: u16,
    is_histogram_supported: u8,
    counter_bit_depth: u8,
    max_histogram_bins: u16,
    reserved3: [c_uint; 10],
}

type SeqFn = unsafe extern "C" fn(*mut c_void, *mut VideoFormat) -> c_int;
type PicFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type DispFn = unsafe extern "C" fn(*mut c_void, *mut DispInfo) -> c_int;

/// CUVIDPARSERPARAMS.
#[repr(C)]
struct ParserParams {
    codec: c_int,
    max_num_decode_surfaces: c_uint,
    clock_rate: c_uint,
    error_threshold: c_uint,
    max_display_delay: c_uint,
    /// bAnnexb:1 | bMemoryOptimize:1 | reserved:30
    flags: c_uint,
    reserved1: [c_uint; 4],
    user_data: *mut c_void,
    sequence: Option<SeqFn>,
    decode: Option<PicFn>,
    display: Option<DispFn>,
    operating_point: *mut c_void,
    sei: *mut c_void,
    reserved2: [*mut c_void; 5],
    ext_video_info: *mut c_void,
}

/// CUVIDSOURCEDATAPACKET.
#[repr(C)]
struct Packet {
    flags: c_ulong,
    payload_size: c_ulong,
    payload: *const u8,
    timestamp: i64,
}

/// CUVIDPARSERDISPINFO.
#[repr(C)]
struct DispInfo {
    picture_index: c_int,
    progressive_frame: c_int,
    top_field_first: c_int,
    repeat_first_field: c_int,
    timestamp: i64,
}

/// CUVIDPROCPARAMS.
#[repr(C)]
struct ProcParams {
    progressive_frame: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    reserved_flags: c_uint,
    reserved_zero: c_uint,
    raw_input_dptr: u64,
    raw_input_pitch: c_uint,
    raw_input_format: c_uint,
    raw_output_dptr: u64,
    raw_output_pitch: c_uint,
    reserved1: c_uint,
    output_stream: *mut c_void,
    reserved: [c_uint; 46],
    histogram_dptr: *mut u64,
    reserved2: [*mut c_void; 1],
}

const _: () = {
    // the layouts the driver reads (LP64; c_ulong is 4 bytes on Windows,
    // where the same declarations give the header's LLP64 layout)
    assert!(std::mem::size_of::<VideoFormat>() == 64);
    assert!(std::mem::size_of::<DispInfo>() == 24);
    assert!(std::mem::offset_of!(ParserParams, user_data) == 40);
    assert!(std::mem::offset_of!(ProcParams, output_stream) == 56);
    assert!(std::mem::size_of::<ProcParams>() == 264);
};

type CuResult = c_int;

/// The libnvcuvid entry points.
struct Nvcuvid {
    _lib: libloading::Library,
    create_parser: unsafe extern "C" fn(*mut *mut c_void, *mut ParserParams) -> CuResult,
    parse: unsafe extern "C" fn(*mut c_void, *mut Packet) -> CuResult,
    destroy_parser: unsafe extern "C" fn(*mut c_void) -> CuResult,
    caps: unsafe extern "C" fn(*mut DecodeCaps) -> CuResult,
    create_decoder: unsafe extern "C" fn(*mut *mut c_void, *mut CreateInfo) -> CuResult,
    destroy_decoder: unsafe extern "C" fn(*mut c_void) -> CuResult,
    decode_picture: unsafe extern "C" fn(*mut c_void, *mut c_void) -> CuResult,
    map: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        *mut u64,
        *mut c_uint,
        *mut ProcParams,
    ) -> CuResult,
    unmap: unsafe extern "C" fn(*mut c_void, u64) -> CuResult,
}

fn nvcuvid() -> Result<&'static Nvcuvid, GpuError> {
    static LIB: OnceLock<Result<Nvcuvid, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        let names: &[&str] = if cfg!(windows) {
            &["nvcuvid.dll"]
        } else {
            &["libnvcuvid.so.1", "libnvcuvid.so"]
        };
        let mut last = String::new();
        for n in names {
            // SAFETY: the driver's own library; its initializers are benign
            match unsafe { libloading::Library::new(*n) } {
                Ok(lib) => return load(lib).map_err(|e| format!("{n}: {e}")),
                Err(e) => last = format!("{n}: {e}"),
            }
        }
        Err(format!(
            "NVDEC is unavailable (the driver's video decode library did not load: {last})"
        ))
    })
    .as_ref()
    .map_err(|e| GpuError::Unsupported(e.clone()))
}

fn load(lib: libloading::Library) -> Result<Nvcuvid, libloading::Error> {
    // SAFETY: the symbols' types are the SDK's prototypes
    unsafe {
        macro_rules! sym {
            ($n:literal) => {
                *lib.get($n)?
            };
        }
        Ok(Nvcuvid {
            create_parser: sym!(b"cuvidCreateVideoParser\0"),
            parse: sym!(b"cuvidParseVideoData\0"),
            destroy_parser: sym!(b"cuvidDestroyVideoParser\0"),
            caps: sym!(b"cuvidGetDecoderCaps\0"),
            create_decoder: sym!(b"cuvidCreateDecoder\0"),
            destroy_decoder: sym!(b"cuvidDestroyDecoder\0"),
            decode_picture: sym!(b"cuvidDecodePicture\0"),
            map: sym!(b"cuvidMapVideoFrame64\0"),
            unmap: sym!(b"cuvidUnmapVideoFrame64\0"),
            _lib: lib,
        })
    }
}

fn cu(what: &str, r: CuResult) -> Result<(), GpuError> {
    if r == 0 {
        Ok(())
    } else {
        Err(GpuError::Driver(format!("{what}: CUresult {r}")))
    }
}

/// How a stream's YCbCr becomes RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
    /// FCC (`matrix_coefficients` 4)
    Fcc,
    /// SMPTE 240M (7)
    Smpte240m,
}

/// Which frames a decoder produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorPath {
    /// What a viewer should see: chroma interpolated at the codec's default
    /// siting (slot 1034), an untagged HD stream read as BT.709 - cameras.
    Camera,
    /// What a video model's processor fed it: transformers loads clips with
    /// PyAV, whose rgb24 frames are FFmpeg's unscaled conversion - chroma
    /// replicated over its 2 x 2 block (slot 1098), the tagged matrix, and
    /// FFmpeg's default (BT.601) when the stream names none.
    Reference,
}

impl Matrix {
    /// From H.264 / H.265 `matrix_coefficients`; unspecified streams get
    /// BT.709 at HD sizes and BT.601 below, as players assume.
    pub fn from_vui(code: u8, height: usize) -> Self {
        match code {
            1 => Matrix::Bt709,
            5 | 6 => Matrix::Bt601,
            9 | 10 => Matrix::Bt2020,
            _ if height >= 720 => Matrix::Bt709,
            _ => Matrix::Bt601,
        }
    }

    /// `sws_getCoefficients(code)`: the matrix FFmpeg converts with when the
    /// caller hands it the frame's colorspace - every code its table does not
    /// name (unspecified, reserved, RGB, YCgCo, ...) is its BT.601 default.
    pub fn from_vui_reference(code: u8) -> Self {
        match code {
            1 => Matrix::Bt709,
            4 => Matrix::Fcc,
            7 => Matrix::Smpte240m,
            9 | 10 => Matrix::Bt2020,
            _ => Matrix::Bt601,
        }
    }
}

/// Slot 1034's coefficients for `matrix` at full or limited (studio) range.
pub fn color(matrix: Matrix, full_range: bool) -> PdVideoColor {
    let (kr, kb) = match matrix {
        Matrix::Bt601 => (0.299f64, 0.114f64),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020 => (0.2627, 0.0593),
        Matrix::Fcc => (0.30, 0.11),
        Matrix::Smpte240m => (0.212, 0.087),
    };
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_scale) = if full_range {
        (0.0, 1.0, 1.0)
    } else {
        (16.0, 255.0 / 219.0, 255.0 / 224.0)
    };
    PdVideoColor {
        y_off: y_off as f32,
        y_scale: y_scale as f32,
        c_scale: c_scale as f32,
        r_cr: (2.0 * (1.0 - kr)) as f32,
        g_cb: (2.0 * kb * (1.0 - kb) / kg) as f32,
        g_cr: (2.0 * kr * (1.0 - kr) / kg) as f32,
        b_cb: (2.0 * (1.0 - kb)) as f32,
        pad: 0.0,
    }
}

/// A decoded picture: interleaved RGB u8, rows `width * 3` bytes.
pub struct VideoFrame {
    pub rgb: CudaSlice<u8>,
    pub width: usize,
    pub height: usize,
    /// the timestamp its access unit was fed with
    pub pts: i64,
}

/// What the stream's sequence header said.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamInfo {
    pub codec: Codec,
    pub width: usize,
    pub height: usize,
    pub coded_width: usize,
    pub coded_height: usize,
    /// frames a second, when the stream signals it
    pub fps: Option<f64>,
    pub matrix: Matrix,
    pub full_range: bool,
    pub progressive: bool,
}

/// The callbacks' state (boxed: the parser holds its address).
struct State {
    lib: &'static Nvcuvid,
    exec: Arc<GpuExecutor>,
    stream: Stream,
    /// a blocking-sync event: waiting on a picture yields the core instead of
    /// spinning on it (a box with many cameras has many decode threads)
    done: cudarc::driver::CudaEvent,
    decoder: *mut c_void,
    info: Option<StreamInfo>,
    color: PdVideoColor,
    /// the decoder's output surface height (the chroma plane follows it)
    surface_h: usize,
    out: Vec<VideoFrame>,
    error: Option<GpuError>,
    path: ColorPath,
    /// which displayed pictures to convert, by timestamp (None = all): the
    /// rest are decoded - later pictures may predict from them - and dropped
    keep: Option<Box<dyn FnMut(i64) -> bool + Send>>,
}

impl State {
    fn sequence(&mut self, f: &VideoFormat) -> Result<c_int, GpuError> {
        let codec = if f.codec == Codec::H264.cuvid() {
            Codec::H264
        } else if f.codec == Codec::Hevc.cuvid() {
            Codec::Hevc
        } else {
            return Err(GpuError::Unsupported(format!("video codec {}", f.codec)));
        };
        if f.chroma_format != CHROMA_420
            || f.bit_depth_luma_minus8 != 0
            || f.bit_depth_chroma_minus8 != 0
        {
            return Err(GpuError::Unsupported(format!(
                "only 8-bit 4:2:0 video is decoded (the stream is chroma format {}, {} bits)",
                f.chroma_format,
                8 + f.bit_depth_luma_minus8 as u32
            )));
        }
        let [l, t, r, b] = f.display_area;
        let (w, h) = ((r - l).max(2) as usize & !1, (b - t).max(2) as usize & !1);
        let mut caps: DecodeCaps = unsafe { std::mem::zeroed() };
        caps.codec = f.codec;
        caps.chroma_format = CHROMA_420;
        // SAFETY: a zeroed caps query
        cu("cuvidGetDecoderCaps", unsafe { (self.lib.caps)(&mut caps) })?;
        if caps.is_supported == 0
            || f.coded_width > caps.max_width
            || f.coded_height > caps.max_height
            || (f.coded_width as u64 >> 4) * (f.coded_height as u64 >> 4) > caps.max_mb_count as u64
        {
            return Err(GpuError::Unsupported(format!(
                "this GPU's video decoder takes {codec:?} up to {}x{}; the stream is {}x{}",
                caps.max_width, caps.max_height, f.coded_width, f.coded_height
            )));
        }
        let fps = (f.frame_rate[0] > 0 && f.frame_rate[1] > 0)
            .then(|| f.frame_rate[0] as f64 / f.frame_rate[1] as f64);
        let full_range = f.video_signal[0] & 0x8 != 0;
        let matrix = match self.path {
            ColorPath::Camera => Matrix::from_vui(f.video_signal[3], h),
            ColorPath::Reference => Matrix::from_vui_reference(f.video_signal[3]),
        };
        let info = StreamInfo {
            codec,
            width: w,
            height: h,
            coded_width: f.coded_width as usize,
            coded_height: f.coded_height as usize,
            fps,
            matrix,
            full_range,
            progressive: f.progressive_sequence != 0,
        };
        let surfaces = (f.min_num_decode_surfaces as c_int).max(1);
        if self.info.as_ref().is_some_and(|i| {
            i.coded_width == info.coded_width
                && i.coded_height == info.coded_height
                && i.width == w
                && i.height == h
        }) && !self.decoder.is_null()
        {
            self.info = Some(info);
            self.color = color(matrix, full_range);
            return Ok(surfaces);
        }
        self.drop_decoder();
        let mut ci: CreateInfo = unsafe { std::mem::zeroed() };
        ci.width = f.coded_width as c_ulong;
        ci.height = f.coded_height as c_ulong;
        ci.max_width = f.coded_width as c_ulong;
        ci.max_height = f.coded_height as c_ulong;
        ci.num_decode_surfaces = surfaces as c_ulong;
        ci.codec = f.codec;
        ci.chroma_format = CHROMA_420;
        ci.creation_flags = CREATE_PREFER_CUVID;
        ci.output_format = SURFACE_NV12;
        ci.deinterlace_mode = if info.progressive {
            DEINT_WEAVE
        } else {
            DEINT_ADAPTIVE
        };
        // crop to the display area, no scaling: the target is its size
        ci.display_area = [
            l as i16,
            t as i16,
            (l as usize + w) as i16,
            (t as usize + h) as i16,
        ];
        ci.target_width = w as c_ulong;
        ci.target_height = h as c_ulong;
        ci.num_output_surfaces = 2;
        let mut dec = std::ptr::null_mut();
        // SAFETY: a filled create-info; the context is current (decode binds it)
        cu("cuvidCreateDecoder", unsafe {
            (self.lib.create_decoder)(&mut dec, &mut ci)
        })?;
        self.decoder = dec;
        self.surface_h = (h + 1) & !1;
        self.info = Some(info);
        self.color = color(matrix, full_range);
        Ok(surfaces)
    }

    fn display(&mut self, d: &DispInfo) -> Result<(), GpuError> {
        let info = self
            .info
            .ok_or_else(|| GpuError::Driver("NVDEC: a picture before any sequence".into()))?;
        if let Some(keep) = self.keep.as_mut()
            && !keep(d.timestamp)
        {
            return Ok(());
        }
        let f = match self.path {
            ColorPath::Camera => self
                .exec
                .kernels
                .video_nv12_rgb
                .ok_or(GpuError::MissingOp("video_nv12_rgb"))?,
            ColorPath::Reference => self
                .exec
                .kernels
                .video_nv12_rgb_ref
                .ok_or(GpuError::MissingOp("video_nv12_rgb_ref"))?,
        };
        let mut pp: ProcParams = unsafe { std::mem::zeroed() };
        pp.progressive_frame = d.progressive_frame;
        pp.second_field = d.repeat_first_field + 1;
        pp.top_field_first = d.top_field_first;
        pp.unpaired_field = (d.repeat_first_field < 0) as c_int;
        pp.output_stream = self.stream.cu_stream() as *mut c_void;
        let (mut dptr, mut pitch) = (0u64, 0 as c_uint);
        // SAFETY: a picture index the parser handed over, a live decoder
        cu("cuvidMapVideoFrame", unsafe {
            (self.lib.map)(
                self.decoder,
                d.picture_index,
                &mut dptr,
                &mut pitch,
                &mut pp,
            )
        })?;
        let (w, h) = (info.width, info.height);
        let converted = (|| {
            let mut rgb = unsafe { self.stream.alloc::<u8>(w * h * 3) }.map_err(drv)?;
            {
                let (op, _g) = rgb.device_ptr_mut(&self.stream);
                let chroma = dptr + pitch as u64 * self.surface_h as u64;
                // SAFETY: the mapped surface holds pitch x surface_h luma rows
                // then the chroma rows; rgb is w * h * 3 bytes
                check(unsafe {
                    f(
                        dptr as *const c_void,
                        chroma as *const c_void,
                        pitch,
                        w as u32,
                        h as u32,
                        &self.color,
                        op as *mut c_void,
                        (w * 3) as u32,
                        0,
                        self.stream.cu_stream() as *mut c_void,
                    )
                })?;
            }
            // the surface goes back to the decoder only once the copy is done
            self.done.record(&self.stream).map_err(drv)?;
            self.done.synchronize().map_err(drv)?;
            Ok::<_, GpuError>(rgb)
        })();
        // SAFETY: the pointer map handed out
        let unmapped = cu("cuvidUnmapVideoFrame", unsafe {
            (self.lib.unmap)(self.decoder, dptr)
        });
        let rgb = converted?;
        unmapped?;
        self.out.push(VideoFrame {
            rgb,
            width: w,
            height: h,
            pts: d.timestamp,
        });
        Ok(())
    }

    fn drop_decoder(&mut self) {
        if !self.decoder.is_null() {
            // SAFETY: created by cuvidCreateDecoder, destroyed once
            unsafe { (self.lib.destroy_decoder)(self.decoder) };
            self.decoder = std::ptr::null_mut();
        }
    }
}

unsafe extern "C" fn on_sequence(user: *mut c_void, f: *mut VideoFormat) -> c_int {
    // SAFETY: user is the boxed State, f the parser's format for this call
    let (s, f) = unsafe { (&mut *(user as *mut State), &*f) };
    match s.sequence(f) {
        Ok(n) => n,
        Err(e) => {
            s.error.get_or_insert(e);
            0
        }
    }
}

unsafe extern "C" fn on_decode(user: *mut c_void, pic: *mut c_void) -> c_int {
    // SAFETY: as above; pic is the parser's CUVIDPICPARAMS, passed through
    let s = unsafe { &mut *(user as *mut State) };
    if s.decoder.is_null() {
        s.error.get_or_insert(GpuError::Driver(
            "NVDEC: a picture before any decoder".into(),
        ));
        return 0;
    }
    match cu("cuvidDecodePicture", unsafe {
        (s.lib.decode_picture)(s.decoder, pic)
    }) {
        Ok(()) => 1,
        Err(e) => {
            s.error.get_or_insert(e);
            0
        }
    }
}

unsafe extern "C" fn on_display(user: *mut c_void, d: *mut DispInfo) -> c_int {
    // SAFETY: as above; a null d marks the end of the stream
    let s = unsafe { &mut *(user as *mut State) };
    if d.is_null() {
        return 1;
    }
    match s.display(unsafe { &*d }) {
        Ok(()) => 1,
        Err(e) => {
            s.error.get_or_insert(e);
            0
        }
    }
}

/// One stream's decoder. Feed it access units (Annex-B, start codes and the
/// parameter sets in band) and take back the pictures they complete.
pub struct VideoDecoder {
    parser: *mut c_void,
    state: Box<State>,
}

// SAFETY: the parser and decoder are used from one thread at a time (every
// entry takes &mut self and makes the context current first)
unsafe impl Send for VideoDecoder {}

impl VideoDecoder {
    pub fn new(exec: Arc<GpuExecutor>, codec: Codec) -> Result<Self, GpuError> {
        Self::with_path(exec, codec, ColorPath::Camera)
    }

    pub fn with_path(
        exec: Arc<GpuExecutor>,
        codec: Codec,
        path: ColorPath,
    ) -> Result<Self, GpuError> {
        let lib = nvcuvid()?;
        match path {
            ColorPath::Camera if exec.kernels.video_nv12_rgb.is_none() => {
                return Err(GpuError::MissingOp("video_nv12_rgb"));
            }
            ColorPath::Reference if exec.kernels.video_nv12_rgb_ref.is_none() => {
                return Err(GpuError::MissingOp("video_nv12_rgb_ref"));
            }
            _ => {}
        }
        let ctx = exec.stream.context().clone();
        ctx.bind_to_thread().map_err(drv)?;
        let stream = exec.stream.beside(ctx.new_stream().map_err(drv)?);
        let done = ctx
            .new_event(Some(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            ))
            .map_err(drv)?;
        let mut state = Box::new(State {
            lib,
            exec,
            stream,
            done,
            decoder: std::ptr::null_mut(),
            info: None,
            color: PdVideoColor::default(),
            surface_h: 0,
            out: Vec::new(),
            error: None,
            path,
            keep: None,
        });
        let mut pp: ParserParams = unsafe { std::mem::zeroed() };
        pp.codec = codec.cuvid();
        pp.max_num_decode_surfaces = 1;
        // the timestamps are ours (whatever clock the caller feeds)
        pp.clock_rate = 0;
        pp.error_threshold = 100;
        // display as soon as decoded: a camera frame is wanted now
        pp.max_display_delay = 0;
        pp.user_data = &mut *state as *mut State as *mut c_void;
        pp.sequence = Some(on_sequence);
        pp.decode = Some(on_decode);
        pp.display = Some(on_display);
        let mut parser = std::ptr::null_mut();
        // SAFETY: filled params; state outlives the parser (dropped after it)
        cu("cuvidCreateVideoParser", unsafe {
            (lib.create_parser)(&mut parser, &mut pp)
        })?;
        Ok(Self { parser, state })
    }

    /// Convert only the displayed pictures `keep` says yes to (by the
    /// timestamp their access unit was fed with); the others are decoded
    /// and dropped. A file read for a handful of sampled frames converts and
    /// holds those alone.
    pub fn set_keep(&mut self, keep: impl FnMut(i64) -> bool + Send + 'static) {
        self.state.keep = Some(Box::new(keep));
    }

    /// The stream's format, once its sequence header has been seen.
    pub fn info(&self) -> Option<StreamInfo> {
        self.state.info
    }

    /// Feed one whole access unit (`pts` on the caller's clock); returns the
    /// pictures that became displayable.
    pub fn decode(&mut self, au: &[u8], pts: i64) -> Result<Vec<VideoFrame>, GpuError> {
        self.feed(au, PKT_TIMESTAMP | PKT_ENDOFPICTURE, pts)
    }

    /// A picture's pixels on the host (on the decoder's own stream, so the
    /// executor's work is not held up).
    pub fn download(&self, f: &VideoFrame) -> Result<Vec<u8>, GpuError> {
        self.state.stream.context().bind_to_thread().map_err(drv)?;
        self.state.stream.clone_dtoh(&f.rgb).map_err(drv)
    }

    /// The end of the stream: every picture still held comes out.
    pub fn flush(&mut self) -> Result<Vec<VideoFrame>, GpuError> {
        self.feed(&[], PKT_ENDOFSTREAM, 0)
    }

    fn feed(&mut self, data: &[u8], flags: c_ulong, pts: i64) -> Result<Vec<VideoFrame>, GpuError> {
        self.state.stream.context().bind_to_thread().map_err(drv)?;
        let mut pkt = Packet {
            flags,
            payload_size: data.len() as c_ulong,
            payload: if data.is_empty() {
                std::ptr::null()
            } else {
                data.as_ptr()
            },
            timestamp: pts,
        };
        // SAFETY: a live parser; the callbacks run on this thread, inside
        let r = unsafe { (self.state.lib.parse)(self.parser, &mut pkt) };
        if let Some(e) = self.state.error.take() {
            self.state.out.clear();
            return Err(e);
        }
        cu("cuvidParseVideoData", r)?;
        Ok(std::mem::take(&mut self.state.out))
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        let _ = self.state.stream.context().bind_to_thread();
        // SAFETY: created in new(), destroyed once; the decoder after it
        unsafe { (self.state.lib.destroy_parser)(self.parser) };
        self.state.drop_decoder();
    }
}

/// Whether this machine can decode video at all (the driver's library).
pub fn available() -> bool {
    nvcuvid().is_ok()
}
