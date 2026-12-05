// PIPNet's decode (Jin et al., "Pixel-in-Pixel Net", IJCV 2021), as its
// reference implementation computes it: each landmark's cell is the argmax
// of its score map (the first on a tie), its position the cell plus its own
// offset, and the result the mean of that position and every prediction its
// meanface neighbours make about it (each neighbour j's k-th neighbour
// offset, read at j's own cell). One block a face, a thread a landmark.
//
// maps: f32 [n][hw][cstride], channels cls [0, L), x [L, 2L), y [2L, 3L),
// neighbour x [3L, 3L + nb L) (landmark j's k-th at 3L + j nb + k), then
// neighbour y; rev: int32 [L][max_len][2] = (j, k) pairs; out: f32
// [n][L][2], positions in the crop's unit square.

__global__ void __launch_bounds__(128) pd_face_pipnet_kernel(const float* __restrict__ maps, uint32_t hw,
                                                             uint32_t gw, uint32_t cstride, uint32_t lms,
                                                             uint32_t nb, const int32_t* __restrict__ rev,
                                                             uint32_t max_len, float inv_scale,
                                                             float* __restrict__ out) {
    extern __shared__ uint32_t pd_pip_cell[];
    const uint32_t img = blockIdx.x;
    const float* m = maps + (size_t)img * hw * cstride;
    for (uint32_t i = threadIdx.x; i < lms; i += blockDim.x) {
        uint32_t best = 0;
        float bv = m[i];
        for (uint32_t c = 1; c < hw; ++c) {
            const float v = m[(size_t)c * cstride + i];
            if (v > bv) {
                bv = v;
                best = c;
            }
        }
        pd_pip_cell[i] = best;
    }
    __syncthreads();
    const uint32_t xo = lms, yo = 2u * lms, nxo = 3u * lms, nyo = 3u * lms + nb * lms;
    for (uint32_t i = threadIdx.x; i < lms; i += blockDim.x) {
        const uint32_t cell = pd_pip_cell[i];
        const float* at = m + (size_t)cell * cstride;
        float sx = ((float)(cell % gw) + at[xo + i]) * inv_scale;
        float sy = ((float)(cell / gw) + at[yo + i]) * inv_scale;
        for (uint32_t r = 0; r < max_len; ++r) {
            const uint32_t j = (uint32_t)rev[(i * max_len + r) * 2u];
            const uint32_t k = (uint32_t)rev[(i * max_len + r) * 2u + 1u];
            const uint32_t cj = pd_pip_cell[j];
            const float* aj = m + (size_t)cj * cstride;
            sx += ((float)(cj % gw) + aj[nxo + j * nb + k]) * inv_scale;
            sy += ((float)(cj / gw) + aj[nyo + j * nb + k]) * inv_scale;
        }
        const float d = (float)(max_len + 1u);
        out[((size_t)img * lms + i) * 2u] = sx / d;
        out[((size_t)img * lms + i) * 2u + 1u] = sy / d;
    }
}

// Slot 1040: (maps, n, hw, gw, cstride, lms, nb, rev, max_len, inv_scale,
// out, stream) - see above; inv_scale = net stride / input side.
PD_EXPORT int pd_face_pipnet(const void* maps, uint32_t n, uint32_t hw, uint32_t gw, uint32_t cstride,
                             uint32_t lms, uint32_t nb, const void* rev, uint32_t max_len, float inv_scale,
                             void* out, void* stream) {
    if (!maps || !rev || !out || hw == 0u || gw == 0u || hw % gw || lms == 0u ||
        cstride < 3u * lms + 2u * nb * lms || lms > 4096u)
        return (int)cudaErrorInvalidValue;
    if (n == 0u) return 0;
    pd_face_pipnet_kernel<<<n, 128u, lms * 4u, (cudaStream_t)stream>>>(
        (const float*)maps, hw, gw, cstride, lms, nb, (const int32_t*)rev, max_len, inv_scale, (float*)out);
    return pd_launch_status();
}
