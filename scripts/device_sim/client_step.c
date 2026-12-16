/* One federated client round in plain C, for ARM instruction counting under QEMU (docs/device_benchmark.md, proxy).
 * Mirrors fedq.fl: MLP n_in-64-32-2 (ReLU), mini-batch SGD with cross-entropy, one local epoch, then per-layer uniform
 * quantization of the update (min/max grid, deterministic rounding) and bit packing, as fedq.quant does.
 * Usage: client_step <phase> <n_in> <rows> <bits>
 *   phase 0 = set up data and weights only, 1 = + local training, 2 = + quantize and pack the update
 * Instruction counts of phase 1 minus 0 (training) and 2 minus 1 (quantize and pack) are taken by the caller.
 * Static buffers only, so the printed footprint is the real RAM the step needs. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H1 64
#define H2 32
#define NOUT 2
#define BS 64
#define MAXIN 128
#define MAXROWS 4096
#define LR 0.2f

static float X[MAXROWS][MAXIN];
static int Y[MAXROWS];
static float W0[H1][MAXIN], B0[H1], W1[H2][H1], B1[H2], W2[NOUT][H2], B2[NOUT];
static float G0[H1][MAXIN], GB0[H1], G1[H2][H1], GB1[H2], G2[NOUT][H2], GB2[NOUT];
static float A0[BS][H1], A1[BS][H2], A2[BS][NOUT], D0[BS][H1], D1[BS][H2], D2[BS][NOUT];
static float REF[(H1 * MAXIN) + H1 + H1 * H2 + H2 + NOUT * H2 + NOUT];
static float UPD[sizeof(REF) / sizeof(float)];
static uint8_t PACK[sizeof(REF) / sizeof(float) * 2 + 64];

static uint32_t rs = 12345u;
static float urand(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return (rs >> 8) * (1.0f / 16777216.0f); }

static int n_in;

static void flat(float *dst) {
    int k = 0;
    for (int i = 0; i < H1; i++) for (int j = 0; j < n_in; j++) dst[k++] = W0[i][j];
    for (int i = 0; i < H1; i++) dst[k++] = B0[i];
    for (int i = 0; i < H2; i++) for (int j = 0; j < H1; j++) dst[k++] = W1[i][j];
    for (int i = 0; i < H2; i++) dst[k++] = B1[i];
    for (int i = 0; i < NOUT; i++) for (int j = 0; j < H2; j++) dst[k++] = W2[i][j];
    for (int i = 0; i < NOUT; i++) dst[k++] = B2[i];
}

static void train_epoch(int rows) {
    for (int s = 0; s + BS <= rows; s += BS) {
        for (int b = 0; b < BS; b++) {
            const float *x = X[s + b];
            for (int i = 0; i < H1; i++) { float a = B0[i]; for (int j = 0; j < n_in; j++) a += W0[i][j] * x[j]; A0[b][i] = a > 0 ? a : 0; }
            for (int i = 0; i < H2; i++) { float a = B1[i]; for (int j = 0; j < H1; j++) a += W1[i][j] * A0[b][j]; A1[b][i] = a > 0 ? a : 0; }
            float z[NOUT];
            for (int i = 0; i < NOUT; i++) { float a = B2[i]; for (int j = 0; j < H2; j++) a += W2[i][j] * A1[b][j]; z[i] = a; }
            float m = z[0] > z[1] ? z[0] : z[1], e0 = expf(z[0] - m), e1 = expf(z[1] - m), t = e0 + e1;
            D2[b][0] = (e0 / t - (Y[s + b] == 0)) / BS; D2[b][1] = (e1 / t - (Y[s + b] == 1)) / BS;
        }
        memset(G0, 0, sizeof G0); memset(G1, 0, sizeof G1); memset(G2, 0, sizeof G2);
        memset(GB0, 0, sizeof GB0); memset(GB1, 0, sizeof GB1); memset(GB2, 0, sizeof GB2);
        for (int b = 0; b < BS; b++) {
            for (int i = 0; i < NOUT; i++) { GB2[i] += D2[b][i]; for (int j = 0; j < H2; j++) G2[i][j] += D2[b][i] * A1[b][j]; }
            for (int j = 0; j < H2; j++) { float d = 0; for (int i = 0; i < NOUT; i++) d += W2[i][j] * D2[b][i]; D1[b][j] = A1[b][j] > 0 ? d : 0; }
            for (int i = 0; i < H2; i++) { GB1[i] += D1[b][i]; for (int j = 0; j < H1; j++) G1[i][j] += D1[b][i] * A0[b][j]; }
            for (int j = 0; j < H1; j++) { float d = 0; for (int i = 0; i < H2; i++) d += W1[i][j] * D1[b][i]; D0[b][j] = A0[b][j] > 0 ? d : 0; }
            for (int i = 0; i < H1; i++) { GB0[i] += D0[b][i]; for (int j = 0; j < n_in; j++) G0[i][j] += D0[b][i] * X[s + b][j]; }
        }
        for (int i = 0; i < H1; i++) { B0[i] -= LR * GB0[i]; for (int j = 0; j < n_in; j++) W0[i][j] -= LR * G0[i][j]; }
        for (int i = 0; i < H2; i++) { B1[i] -= LR * GB1[i]; for (int j = 0; j < H1; j++) W1[i][j] -= LR * G1[i][j]; }
        for (int i = 0; i < NOUT; i++) { B2[i] -= LR * GB2[i]; for (int j = 0; j < H2; j++) W2[i][j] -= LR * G2[i][j]; }
    }
}

/* per-layer min/max uniform quantization and packing, layer sizes as in fedq.quant (weights and bias separately) */
static size_t quant_pack(const float *u, int bits, size_t *out_bytes_unused) {
    int sizes[6] = {H1 * n_in, H1, H2 * H1, H2, NOUT * H2, NOUT};
    size_t pos = 0, off = 0; uint64_t acc = 0; int nacc = 0; (void)out_bytes_unused;
    for (int l = 0; l < 6; l++) {
        const float *v = u + off; int n = sizes[l];
        float lo = v[0], hi = v[0];
        for (int i = 1; i < n; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
        uint32_t levels = bits >= 32 ? 0 : (1u << bits) - 1u;
        float s = hi > lo ? (hi - lo) / (float)levels : 0.f, inv = s > 0 ? 1.f / s : 0.f;
        memcpy(PACK + pos, &lo, 4); memcpy(PACK + pos + 4, &s, 4); pos += 8;
        for (int i = 0; i < n; i++) {
            uint32_t q = (uint32_t)(((v[i] - lo) * inv) + 0.5f); if (q > levels) q = levels;
            acc |= (uint64_t)q << nacc; nacc += bits;
            while (nacc >= 8) { PACK[pos++] = (uint8_t)acc; acc >>= 8; nacc -= 8; }
        }
        if (nacc) { PACK[pos++] = (uint8_t)acc; acc = 0; nacc = 0; }
        off += n;
    }
    return pos;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: client_step phase n_in rows bits\n"); return 2; }
    int phase = atoi(argv[1]); n_in = atoi(argv[2]); int rows = atoi(argv[3]), bits = atoi(argv[4]);
    if (n_in > MAXIN || rows > MAXROWS || bits < 2 || bits > 16) return 2;
    for (int r = 0; r < rows; r++) { Y[r] = urand() < 0.5f; for (int j = 0; j < n_in; j++) X[r][j] = (urand() - 0.5f) * 2.f + (Y[r] ? 0.3f : 0.f); }
    float s0 = sqrtf(2.f / n_in), s1 = sqrtf(2.f / H1), s2 = sqrtf(2.f / H2);
    for (int i = 0; i < H1; i++) for (int j = 0; j < n_in; j++) W0[i][j] = (urand() - 0.5f) * 2.f * s0;
    for (int i = 0; i < H2; i++) for (int j = 0; j < H1; j++) W1[i][j] = (urand() - 0.5f) * 2.f * s1;
    for (int i = 0; i < NOUT; i++) for (int j = 0; j < H2; j++) W2[i][j] = (urand() - 0.5f) * 2.f * s2;
    flat(REF);
    size_t packed = 0;
    if (phase >= 1) train_epoch(rows);
    float chk = 0;
    if (phase >= 1) { float now[sizeof REF / sizeof(float)]; flat(now); int n = H1 * n_in + H1 + H2 * H1 + H2 + NOUT * H2 + NOUT;
        for (int i = 0; i < n; i++) { UPD[i] = now[i] - REF[i]; chk += UPD[i]; } }
    if (phase >= 2) { packed = quant_pack(UPD, bits, NULL); for (size_t i = 0; i < packed; i++) chk += PACK[i]; }
    size_t ram = sizeof X + sizeof Y + sizeof W0 + sizeof W1 + sizeof W2 + sizeof G0 + sizeof G1 + sizeof A0 + sizeof A1 + sizeof D0 + sizeof D1 + sizeof REF + sizeof UPD + sizeof PACK;
    printf("phase=%d n_in=%d rows=%d bits=%d packed_bytes=%zu static_ram_bytes=%zu checksum=%.6f\n", phase, n_in, rows, bits, packed, ram, chk);
    return 0;
}
