// sr_kernels.cu -- the fast lash renderer's GPU kernels (compute-shader style, one thread per pixel / per tile; GLSL-portable maths).
// Techniques (re-implemented, see SHADER_RENDER/RESULTS.md): analytic coverage of a blurred tapered segment (iq's capsule distance
// sdSegment + the erf box-filter of a 1D box convolved with a Gaussian: 'filterable procedurals' idea, the pixel footprint added as
// variance 1/12); tile binning in screen space (many-instance acceleration: per-tile ordered lists, the 'grid in a shader'
// pattern); soft shadow of a tube from a spherical LED as the exact fraction of the LED disc covered by an angular band (cf. iq's
// analytic sphere / capsule soft shadows, here exact for a locally straight blocker); lash-major order so the per-lash union of
// segments is a max, and lashes compose by transmission products (log sums).
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#define TILE 16

// ------------------------------------------------------------------------------------------------ 2D segments (camera)
// seg2d: (S, 10) float: ax, ay, bx, by, wa, wb (full projected width, px), sa, sb (blur sigma across, px, incl. defocus, PSF, motion),
//        za, zb (camera depth, mm): hidden where deeper than the occluder depth map (head / lid margin / globe), as a z-buffer
// segl:  (S) int lash index (lash-major order), rho (L) float
__global__ void k_bin2d(const float* __restrict__ seg, int S, int x0, int y0, int ntx, int nty, int cap, int* __restrict__ cnt, int* __restrict__ lst)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= ntx * nty) return;
    float tx0 = x0 + (t % ntx) * TILE - 0.5f, ty0 = y0 + (t / ntx) * TILE - 0.5f, tx1 = tx0 + TILE, ty1 = ty0 + TILE;
    int n = 0;
    for (int s = 0; s < S; s++)
    {
        const float* g = seg + 10 * s; float r = 0.5f * fmaxf(g[4], g[5]) + 3.2f * fmaxf(g[6], g[7]) + 1.0f;
        float bx0 = fminf(g[0], g[2]) - r, bx1 = fmaxf(g[0], g[2]) + r, by0 = fminf(g[1], g[3]) - r, by1 = fmaxf(g[1], g[3]) + r;
        if (bx1 < tx0 || bx0 > tx1 || by1 < ty0 || by0 > ty1) continue;
        // tighter: distance from the tile centre to the segment vs (tile half-diagonal + r)
        float cx = 0.5f * (tx0 + tx1), cy = 0.5f * (ty0 + ty1), ex = g[2] - g[0], ey = g[3] - g[1];
        float h = fminf(fmaxf(((cx - g[0]) * ex + (cy - g[1]) * ey) / fmaxf(ex * ex + ey * ey, 1e-12f), 0.f), 1.f);
        float dx = cx - g[0] - h * ex, dy = cy - g[1] - h * ey; if (sqrtf(dx * dx + dy * dy) > r + 0.7072f * TILE) continue;
        if (n < cap) lst[t * cap + n] = s; n++;
    }
    cnt[t] = n;
}

__device__ __forceinline__ float cov2d(const float* g, float px, float py, float zocc)
{
    float ex = g[2] - g[0], ey = g[3] - g[1]; float L2 = fmaxf(ex * ex + ey * ey, 1e-12f);
    float h = fminf(fmaxf(((px - g[0]) * ex + (py - g[1]) * ey) / L2, 0.f), 1.f);
    float dx = px - g[0] - h * ex, dy = py - g[1] - h * ey; float d = sqrtf(dx * dx + dy * dy);
    if (g[8] + h * (g[9] - g[8]) > zocc) return 0.f;                         // behind the skin / lid / globe at this pixel
    float w = 0.5f * (g[4] + h * (g[5] - g[4])); float s = g[6] + h * (g[7] - g[6]);
    float sg = sqrtf(s * s + 1.0f / 12.0f) * 1.41421356f;                    // + the pixel's box footprint (variance 1/12)
    if (d - w > 3.5f * sg) return 0.f;
    return 0.5f * (erff((w - d) / sg) + erff((w + d) / sg));
}

// log transmission of the camera rays: S(p) = sum_lashes log(1 - rho_l max_{s in l} cov_s(p))
__global__ void k_raster2d(const float* __restrict__ seg, const int* __restrict__ segl, const float* __restrict__ rho, const int* __restrict__ cnt,
                           const int* __restrict__ lst, int cap, int x0, int y0, int w, int h, int ntx, const float* __restrict__ zocc, int zw, int zx, int zy,
                           float* __restrict__ Sout)
{
    int ix = blockIdx.x * TILE + threadIdx.x, iy = blockIdx.y * TILE + threadIdx.y; int t = blockIdx.y * ntx + blockIdx.x;
    __shared__ int sl[1024]; __shared__ int sn;
    if (threadIdx.x == 0 && threadIdx.y == 0) sn = min(cnt[t], min(cap, 1024));
    __syncthreads();
    for (int k = threadIdx.y * TILE + threadIdx.x; k < sn; k += TILE * TILE) sl[k] = lst[t * cap + k];
    __syncthreads();
    if (ix >= w || iy >= h) return;
    float px = x0 + ix, py = y0 + iy; float S = 0.f, m = 0.f; int cur = -1;
    float zo = zocc[(iy + zy) * zw + ix + zx];
    for (int k = 0; k < sn; k++)
    {
        int s = sl[k]; int l = segl[s];
        if (l != cur) { if (cur >= 0 && m > 0.f) S += log1pf(-fminf(rho[cur] * m, 0.999f)); cur = l; m = 0.f; }
        m = fmaxf(m, cov2d(seg + 10 * s, px, py, zo));
    }
    if (cur >= 0 && m > 0.f) S += log1pf(-fminf(rho[cur] * m, 0.999f));
    Sout[iy * w + ix] = S;
}

// ------------------------------------------------------------------------------------------------ 3D segments (LED shadows, glint bites)
// seg3d: (S, 8): Ax Ay Az Bx By Bz ra rb (tube radius, mm)
__device__ __forceinline__ void seg_seg(const float* P0, const float* P1, const float* Q0, const float* Q1, float& s, float& t, float& d2)
{   // closest points of segments P0P1 and Q0Q1 (clamped; Ericson, Real-Time Collision Detection 5.1.9)
    float d1[3] = {P1[0] - P0[0], P1[1] - P0[1], P1[2] - P0[2]}, d2v[3] = {Q1[0] - Q0[0], Q1[1] - Q0[1], Q1[2] - Q0[2]}, r[3] = {P0[0] - Q0[0], P0[1] - Q0[1], P0[2] - Q0[2]};
    float a = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2], e = d2v[0] * d2v[0] + d2v[1] * d2v[1] + d2v[2] * d2v[2], f = d2v[0] * r[0] + d2v[1] * r[1] + d2v[2] * r[2];
    float c = d1[0] * r[0] + d1[1] * r[1] + d1[2] * r[2], b = d1[0] * d2v[0] + d1[1] * d2v[1] + d1[2] * d2v[2], den = a * e - b * b;
    s = den > 1e-12f ? fminf(fmaxf((b * f - c * e) / den, 0.f), 1.f) : 0.f;
    t = (b * s + f) / fmaxf(e, 1e-12f);
    if (t < 0.f) { t = 0.f; s = fminf(fmaxf(-c / fmaxf(a, 1e-12f), 0.f), 1.f); }
    else if (t > 1.f) { t = 1.f; s = fminf(fmaxf((b - c) / fmaxf(a, 1e-12f), 0.f), 1.f); }
    float dx = P0[0] + s * d1[0] - Q0[0] - t * d2v[0], dy = P0[1] + s * d1[1] - Q0[1] - t * d2v[1], dz = P0[2] + s * d1[2] - Q0[2] - t * d2v[2];
    d2 = dx * dx + dy * dy + dz * dz;
}
// per (channel, tile): receiver bounding sphere (C, R) (tsph: (Ch, T, 4)); light per channel (lite: (Ch, 4) pos + radius)
__global__ void k_bin3d(const float* __restrict__ seg, int S, const float* __restrict__ tsph, const float* __restrict__ lite, int T, int Ch, int cap,
                        int* __restrict__ cnt, int* __restrict__ lst)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= T * Ch) return; int c = id / T;
    const float* sp = tsph + 4 * id; const float* L = lite + 4 * c;
    if (sp[3] < 0.f) { cnt[id] = 0; return; }                                 // no receiver in this tile for this channel
    float Q0[3] = {sp[0], sp[1], sp[2]}, Q1[3] = {L[0], L[1], L[2]};
    int n = 0;
    for (int s = 0; s < S; s++)
    {
        const float* g = seg + 8 * s; float ss, tt, d2; seg_seg(g, g + 3, Q0, Q1, ss, tt, d2);
        float lim = sp[3] + L[3] + fmaxf(g[6], g[7]) + 0.02f;
        if (d2 > lim * lim || tt < 1e-4f) continue;
        if (n < cap) lst[id * cap + n] = s; n++;
    }
    cnt[id] = n;
}
// fraction of the unit disc with x < u
__device__ __forceinline__ float discF(float u) { u = fminf(fmaxf(u, -1.f), 1.f); return 0.5f + (u * sqrtf(fmaxf(1.f - u * u, 0.f)) + asinf(u)) * (1.f / CUDART_PI_F); }
// per pixel and channel: log transmission toward the light through the lashes (soft: LED disc of radius rl seen from the origin)
// orig: (Ch, h, w, 4): origin xyz + valid flag
__global__ void k_raster3d(const float* __restrict__ seg, const int* __restrict__ segl, const float* __restrict__ rho, const float* __restrict__ orig,
                           const float* __restrict__ lite, const int* __restrict__ cnt, const int* __restrict__ lst, int cap, int w, int h, int ntx, int T,
                           float* __restrict__ Sout)
{
    int ix = blockIdx.x * TILE + threadIdx.x, iy = blockIdx.y * TILE + threadIdx.y, c = blockIdx.z; int t = blockIdx.y * ntx + blockIdx.x; int id = c * T + t;
    __shared__ int sl[1024]; __shared__ int sn;
    if (threadIdx.x == 0 && threadIdx.y == 0) sn = min(cnt[id], min(cap, 1024));
    __syncthreads();
    for (int k = threadIdx.y * TILE + threadIdx.x; k < sn; k += TILE * TILE) sl[k] = lst[id * cap + k];
    __syncthreads();
    if (ix >= w || iy >= h) return;
    const float* O = orig + 4 * ((size_t)c * h * w + iy * w + ix); float S = 0.f;
    if (O[3] > 0.5f && sn > 0)
    {
        const float* L = lite + 4 * c; float Q1[3] = {L[0], L[1], L[2]}; float Dx = L[0] - O[0], Dy = L[1] - O[1], Dz = L[2] - O[2]; float D = sqrtf(Dx * Dx + Dy * Dy + Dz * Dz);
        float aL = fmaxf(L[3], 1e-3f) / D; float m = 0.f; int cur = -1;
        for (int k = 0; k < sn; k++)
        {
            int s = sl[k]; int l = segl[s]; const float* g = seg + 8 * s;
            if (l != cur) { if (cur >= 0 && m > 0.f) S += log1pf(-fminf(rho[cur] * m, 0.999f)); cur = l; m = 0.f; }
            float ss, tt, d2; seg_seg(g, g + 3, O, Q1, ss, tt, d2);
            float dist = tt * D; if (dist < 1e-3f || tt >= 1.f) continue;           // blocker must lie between the receiver and the light
            float r = g[6] + ss * (g[7] - g[6]); float aw = r / dist, dl = sqrtf(d2) / dist;
            float cv = discF((dl + aw) / aL) - discF((dl - aw) / aL);
            m = fmaxf(m, cv);
        }
        if (cur >= 0 && m > 0.f) S += log1pf(-fminf(rho[cur] * m, 0.999f));
    }
    Sout[(size_t)c * h * w + iy * w + ix] = S;
}

// ------------------------------------------------------------------------------------------------ host wrappers
std::vector<torch::Tensor> bin2d(torch::Tensor seg, int x0, int y0, int w, int h, int cap)
{
    int S = seg.size(0), ntx = (w + TILE - 1) / TILE, nty = (h + TILE - 1) / TILE;
    auto cnt = torch::zeros({ntx * nty}, seg.options().dtype(torch::kInt32)); auto lst = torch::zeros({ntx * nty * cap}, seg.options().dtype(torch::kInt32));
    int th = 128; k_bin2d<<<(ntx * nty + th - 1) / th, th>>>(seg.data_ptr<float>(), S, x0, y0, ntx, nty, cap, cnt.data_ptr<int>(), lst.data_ptr<int>());
    return {cnt, lst};
}
torch::Tensor raster2d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor cnt, torch::Tensor lst, int cap, int x0, int y0, int w, int h,
                       torch::Tensor zocc, int zx, int zy)
{
    int ntx = (w + TILE - 1) / TILE, nty = (h + TILE - 1) / TILE; auto out = torch::zeros({h, w}, seg.options());
    dim3 B(TILE, TILE), G(ntx, nty);
    k_raster2d<<<G, B>>>(seg.data_ptr<float>(), segl.data_ptr<int>(), rho.data_ptr<float>(), cnt.data_ptr<int>(), lst.data_ptr<int>(), cap, x0, y0, w, h, ntx, zocc.data_ptr<float>(), (int)zocc.size(1), zx, zy, out.data_ptr<float>());
    return out;
}
std::vector<torch::Tensor> bin3d(torch::Tensor seg, torch::Tensor tsph, torch::Tensor lite, int cap)
{
    int S = seg.size(0), Ch = tsph.size(0), T = tsph.size(1);
    auto cnt = torch::zeros({Ch * T}, seg.options().dtype(torch::kInt32)); auto lst = torch::zeros({Ch * T * cap}, seg.options().dtype(torch::kInt32));
    int th = 128; k_bin3d<<<(Ch * T + th - 1) / th, th>>>(seg.data_ptr<float>(), S, tsph.data_ptr<float>(), lite.data_ptr<float>(), T, Ch, cap, cnt.data_ptr<int>(), lst.data_ptr<int>());
    return {cnt, lst};
}
torch::Tensor raster3d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor orig, torch::Tensor lite, torch::Tensor cnt, torch::Tensor lst, int cap)
{
    int Ch = orig.size(0), h = orig.size(1), w = orig.size(2), ntx = (w + TILE - 1) / TILE, nty = (h + TILE - 1) / TILE;
    auto out = torch::zeros({Ch, h, w}, seg.options()); dim3 B(TILE, TILE), G(ntx, nty, Ch);
    k_raster3d<<<G, B>>>(seg.data_ptr<float>(), segl.data_ptr<int>(), rho.data_ptr<float>(), orig.data_ptr<float>(), lite.data_ptr<float>(), cnt.data_ptr<int>(),
                         lst.data_ptr<int>(), cap, w, h, ntx, ntx * nty, out.data_ptr<float>());
    return out;
}
