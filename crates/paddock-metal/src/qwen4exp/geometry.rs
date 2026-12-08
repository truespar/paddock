//! Validated execution profiles for the two Qwen hyper-connection families.
//! A profile belongs to a model/device, never to process-global mutable state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub width: usize,
    pub low: usize,
    pub layers: usize,
    pub heads: usize,
    pub value_heads: usize,
    pub experts: usize,
    pub active: usize,
    pub ff: usize,
    pub max_context: usize,
}

impl Geometry {
    pub const FLASH: Self = Self {
        width: 2560,
        low: 320,
        layers: 48,
        heads: 24,
        value_heads: 48,
        experts: 512,
        active: 10,
        ff: 640,
        max_context: 262144,
    };
    pub const QWEN4: Self = Self {
        width: 2048,
        low: 256,
        layers: 40,
        heads: 16,
        value_heads: 32,
        experts: 256,
        active: 8,
        ff: 512,
        max_context: 1048576,
    };
    pub const fn wide(self) -> usize {
        self.width * 4
    }
    pub const fn query(self) -> usize {
        self.heads * 256
    }
    pub const fn value(self) -> usize {
        self.value_heads * 128
    }
    pub const fn conv(self) -> usize {
        4096 + self.value()
    }
    pub const fn cells(self) -> usize {
        self.value_heads * 128 * 128
    }
    pub const fn qwen4(self) -> bool {
        self.width == Self::QWEN4.width
    }
}
