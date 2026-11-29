// features.h -- the board's feature pipeline (Module 2 starter)
// It follows the definition in your handout exactly:
//   frame -> Hann (symmetric, numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
// Pure C++, no Arduino calls, so it also compiles on a laptop for testing.
//
// Mission 3 changes (team 25):
//   * radix-2 FFT with a twiddle table built once in begin()  (was: O(N*win) DFT calling cosf/sinf
//     2*257*480 = 246,720 times per frame)
//   * bit-reversal table, so windowing writes straight into FFT order
//   * mel sums only over each triangle's non-zero bins
// The original DFT is still here: set pipeline.slow = true (STREAM ... slow=1) to time the "before".
// Checked against the NumPy recipe by tests/test_features_host.py (max diff must stay < 0.05 dB).
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;
  bool slow = false;   // true = the original textbook DFT (kept to measure "before" on the board)

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    window = alloc(c.win); re = alloc(c.nfft); im = alloc(c.nfft); pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb); melv = alloc(c.mels);
   
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    twc = alloc(c.nfft / 2); tws = alloc(c.nfft / 2);
    rev = (uint16_t *)malloc(sizeof(uint16_t) * c.nfft);
    if (!window || !re || !im || !pw || !melw || !melv || (c.mfcc && !dct) || !twc || !tws || !rev) { end(); return false; }
    // twiddle table: cos/sin computed once here, never inside compute()
    for (int k = 0; k < c.nfft / 2; k++) {
      double a = 2.0 * M_PI * k / c.nfft;
      twc[k] = (float)cos(a); tws[k] = (float)sin(a);
    }
    int bits = 0; while ((1 << bits) < c.nfft) bits++;
    for (int i = 0; i < c.nfft; i++) {
      int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = (uint16_t)r;
    }
    // first/last non-zero bin of each mel triangle, so the band sums skip the zeros
    mlo = (int *)malloc(sizeof(int) * c.mels); mhi = (int *)malloc(sizeof(int) * c.mels);
    if (!mlo || !mhi) { end(); return false; }
    for (int n = 0; n < c.win; n++) window[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (c.win - 1));
    // HTK mel filterbank
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    for (int m = 0; m < c.mels; m++)
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft, lo = edge[m], ce = edge[m + 1], hi = edge[m + 2], w = 0;
        if (f > lo && f <= ce) w = (f - lo) / (ce - lo);
        else if (f > ce && f < hi) w = (hi - f) / (hi - ce);
        melw[(size_t)m * nb + k] = (float)w;
      }
    free(edge);
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb; int lo = 0, hi = nb;
      while (lo < nb && w[lo] == 0.0f) lo++;
      while (hi > lo && w[hi - 1] == 0.0f) hi--;
      mlo[m] = lo; mhi[m] = hi;
    }
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    if (slow) {
      for (int n = 0; n < c.win; n++) { re[n] = frame[n] * window[n]; im[n] = 0; }
      for (int n = c.win; n < c.nfft; n++) { re[n] = 0; im[n] = 0; }
      dft();
    } else {
      // windowed samples go straight to their bit-reversed slot; padding is zero
      for (int n = 0; n < c.nfft; n++) { re[rev[n]] = n < c.win ? frame[n] * window[n] : 0.0f; im[n] = 0; }
      fft();
    }
    const float inv = 1.0f / c.nfft;
    for (int k = 0; k < nb; k++) pw[k] = (re[k] * re[k] + im[k] * im[k]) * inv;
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb; float s = 0;
      for (int k = mlo[m]; k < mhi[m]; k++) s += w[k] * pw[k];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &re, &im, &pw, &melw, &melv, &dct};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(twc); free(tws); free(rev); free(mlo); free(mhi);
    twc = tws = nullptr; rev = nullptr; mlo = mhi = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0;
  float *window = nullptr, *re = nullptr, *im = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *twc = nullptr, *tws = nullptr;
  uint16_t *rev = nullptr;
  int *mlo = nullptr, *mhi = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }

  // Iterative radix-2 decimation-in-time FFT on re/im (input already in bit-reversed order).
  // N/2*log2(N) butterflies, each using a twiddle from the table: no cosf/sinf per frame.
  void fft() {
    const int N = c.nfft;
    for (int len = 2; len <= N; len <<= 1) {
      const int half = len >> 1, step = N / len;
      for (int i = 0; i < N; i += len)
        for (int j = 0; j < half; j++) {
          const float wr = twc[j * step], wi = -tws[j * step];   // e^{-j 2 pi j/len}
          const int a = i + j, b = a + half;
          const float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
        }
    }
  }

  // The discrete Fourier transform, straight from the formula:
  //   X[k] = sum over n of x[n] * (cos(2*pi*k*n/N) - j*sin(2*pi*k*n/N))
  // Only the first nfft/2+1 outputs are needed (the rest mirror them).
  void dft() {
    static float xr[2048];
    memcpy(xr, re, sizeof(float) * c.nfft);
    for (int k = 0; k < nb; k++) {
      float sr = 0, si = 0;
      for (int n = 0; n < c.win; n++) {          // samples past win are zero padding
        float a = 2.0f * (float)M_PI * k * n / c.nfft;
        sr += xr[n] * cosf(a);
        si -= xr[n] * sinf(a);
      }
      re[k] = sr; im[k] = si;
    }
  }
};
