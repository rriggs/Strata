// tests/rope_table_test.cpp - the host float64 RoPE table, checked at short and long positions.
//
// Ported from the upstream numerical-reference test (docs/NUMERICAL_REFERENCE.md, "Precise RoPE tables"),
// adapted to Strata's builder: no elastic `p0` chunk argument here, so the chunked-build check that upstream
// carries is absent rather than faked.
//
// What it holds:
//   - unscaled, linear and YaRN tables at positions 0, 1, 32767, 32768, 131071, 262143 and 262144, against an
//     INDEPENDENT long-double reference (the engine's own arithmetic is float64 pow/cos/sin; the reference is
//     long double), tolerance 3e-7 per entry;
//   - the default configuration's identity: a default-constructed RopeScaling builds the same table as the
//     five-argument unscaled builder, bit for bit.
//
// Why 262144: it is the artifact's trained context and the number of positions the engine actually serves.
// The previous check (rope_parity) exercised 32 positions, so a table error that only appears past 2^17 was
// invisible to the whole suite.
#include "strata/kernels/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::kernels;

namespace {

constexpr int kNrot = 64;         // this artifact's rotary width (64 of 256 head dims)
constexpr int kHalf = kNrot / 2;  // pairs per position
constexpr int kEnd = 262145;      // positions [0, kEnd)
constexpr double kTolerance = 3e-7;

const int kPositions[] = {0, 1, 32767, 32768, 131071, 262143, 262144};

/// The reference value for one (position, pair) in long double. The YaRN ramp stays float32 on purpose: the
/// engine's rope_yarn_ramp is a float32 helper by design (ggml's too), so the reference mirrors the contract
/// rather than inventing a stricter one the engine never promised.
void reference_cs(const RopeScaling& sc, bool scaled, int p, int i, long double& cos_out, long double& sin_out) {
    const long double inv = std::pow((long double) sc.freq_base, -(long double) i / (long double) kHalf);
    const long double extrap = (long double) p * inv;
    long double angle = extrap;
    long double mag = 1.0L;
    if (scaled) {
        const long double fs = (long double) sc.freq_scale();
        angle = fs * extrap;
        if (sc.ext_factor != 0) {
            double cd[2];
            sc.corr_dims(kNrot, cd);
            const float lo = (float) cd[0], hi = (float) cd[1];
            const float ratio = ((float) i - lo) / std::max(0.001f, hi - lo);
            const float ramp = (1.0f - std::clamp(ratio, 0.0f, 1.0f)) * (float) sc.ext_factor;
            angle = fs * extrap * (1.0L - (long double) ramp) + extrap * (long double) ramp;
            mag = (long double) sc.attn_factor * (1.0L + 0.1L * std::log(1.0L / fs));
        } else {
            mag = (long double) sc.attn_factor;
        }
    }
    cos_out = std::cos(angle) * mag;
    sin_out = std::sin(angle) * mag;
}

const char* type_name(RopeScalingType t) {
    return t == RopeScalingType::None ? "none" : t == RopeScalingType::Linear ? "linear" : "YaRN";
}

}  // namespace

int main() {
    int bad = 0;

    for (RopeScalingType type : {RopeScalingType::None, RopeScalingType::Linear, RopeScalingType::YaRN}) {
        RopeScaling sc;
        sc.type = type;
        sc.factor = type == RopeScalingType::None ? 1.0 : 4.0;
        sc.ext_factor = type == RopeScalingType::YaRN ? 1.0 : 0.0;

        std::vector<float> c((size_t) kEnd * kHalf), s(c.size());
        build_rope_table(kNrot, sc, kEnd, c.data(), s.data());

        double worst = 0;
        int worst_p = 0, worst_i = 0;
        for (int p : kPositions) {
            for (int i = 0; i < kHalf; ++i) {
                long double rc = 0, rs = 0;
                reference_cs(sc, type != RopeScalingType::None, p, i, rc, rs);
                const size_t at = (size_t) p * kHalf + i;
                const double err = std::max(std::fabs((double) c[at] - (double) rc),
                                            std::fabs((double) s[at] - (double) rs));
                if (!std::isfinite(c[at]) || !std::isfinite(s[at]) || err > kTolerance) {
                    if (bad < 8)
                        std::printf("  FAIL %-6s p=%d pair=%d cos=%.9g ref=%.9Lg sin=%.9g ref=%.9Lg err=%.3g\n",
                                    type_name(type), p, i, c[at], rc, s[at], rs, err);
                    ++bad;
                }
                if (err > worst) { worst = err; worst_p = p; worst_i = i; }
            }
        }
        std::printf("RoPE %-6s positions 0..262144 x %d pairs: reference max abs %.3g (p=%d pair=%d)\n",
                    type_name(type), kHalf, worst, worst_p, worst_i);
    }

    // The identity gate: a default-constructed RopeScaling must reproduce the unscaled builder bit for bit.
    {
        RopeScaling def;  // type None, freq_base 1e7, factor 1 - the engine's defaults
        std::vector<float> a((size_t) kEnd * kHalf), b(a.size()), c2(a.size()), d2(a.size());
        build_rope_table(kNrot, def, kEnd, a.data(), b.data());
        build_rope_table(kNrot, def.freq_base, kEnd, c2.data(), d2.data());
        if (std::memcmp(a.data(), c2.data(), a.size() * sizeof(float)) != 0 ||
            std::memcmp(b.data(), d2.data(), b.size() * sizeof(float)) != 0) {
            std::printf("  FAIL default RopeScaling is not bit-identical to the unscaled builder\n");
            ++bad;
        } else {
            std::printf("RoPE default RopeScaling == unscaled builder: bit-exact over %zu entries\n", a.size());
        }
    }

    std::printf("rope_table_test: %d failures\n", bad);
    return bad ? 1 : 0;
}
