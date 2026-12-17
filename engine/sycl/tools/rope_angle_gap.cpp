// tools/rope_angle_gap.cpp - how far the analytic rotation path sits from the float64 table.
//
// The engine has two angle sources for the same rotation:
//
//   TABLE     build_rope_table(): float64 pow, angle, cos and sin, cast to float32 once.
//   ANALYTIC  what prefill, the native rope (--native-rope) and the native indexer compute in float32:
//             theta_scale = powf(freq_base, -2/n_rot), then theta = (float)pos * powf(theta_scale, pair),
//             then rope_scaled_angle() -> cosf/sinf. STRATA_ROPE_TABLE=1 makes those kernels read the table
//             instead.
//
// Decode's default path already uses the table, so this gap is what prefill has been computing all along
// against a KV cache decode fills from the table. This tool measures it exactly as the kernels compute it,
// without needing the card: same float32 operations, same order, through position 262144.
#include "strata/kernels/rope.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::kernels;

namespace {

constexpr int kNrot = 64;
constexpr int kHalf = kNrot / 2;

/// The analytic path's cos/sin for one (position, pair), in the kernels' own float32 arithmetic.
void analytic_cs(const RopeScaling& sc, int pos, int pair, float& c, float& s) {
    const float theta_scale = std::pow((float) sc.freq_base, -2.0f / (float) kNrot);  // powf, as the host does
    const float theta_extrap = (float) pos * std::pow(theta_scale, (float) pair);     // dpct::pow == powf
    const RopeKernelArgs a = sc.kernel_args(kNrot);
    rope_scaled_angle(theta_extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, c,
                      s);
}

void report(const char* label, const RopeScaling& sc, int end) {
    std::vector<float> tc((size_t) end * kHalf), ts(tc.size());
    build_rope_table(kNrot, sc, end, tc.data(), ts.data());

    double worst = 0;
    int worst_p = 0, worst_i = 0;
    double worst_angle = 0;
    long bad_1e5 = 0, bad_1e4 = 0, total = 0;
    for (int p = 0; p < end; ++p) {
        for (int i = 0; i < kHalf; ++i) {
            float ac = 0, as = 0;
            analytic_cs(sc, p, i, ac, as);
            const size_t at = (size_t) p * kHalf + i;
            const double err = std::max(std::fabs((double) ac - tc[at]), std::fabs((double) as - ts[at]));
            if (err > worst) { worst = err; worst_p = p; worst_i = i; }
            // The implied angle error, from the rotation the pair applies: atan2 difference, wrapped.
            double dang = std::remainder(std::atan2(as, ac) - std::atan2(ts[at], tc[at]), 2.0 * M_PI);
            if (std::fabs(dang) > worst_angle) worst_angle = std::fabs(dang);
            ++total;
            if (err > 1e-5) ++bad_1e5;
            if (err > 1e-4) ++bad_1e4;
        }
    }
    std::printf("%s (positions 0..%d, %d pairs, %ld entries)\n", label, end - 1, kHalf, total);
    std::printf("  worst |cos/sin| gap            %.4g  (p=%d pair=%d)\n", worst, worst_p, worst_i);
    std::printf("  worst implied angle error      %.4g rad (%.4g deg)\n", worst_angle, worst_angle * 180.0 / M_PI);
    std::printf("  entries over 1e-5 / 1e-4       %ld / %ld  (%.4f%% / %.4f%%)\n", bad_1e5, bad_1e4,
                100.0 * (double) bad_1e5 / (double) total, 100.0 * (double) bad_1e4 / (double) total);
}

}  // namespace

int main() {
    {
        RopeScaling sc;  // the production configuration: no scaling, trained geometry
        report("unscaled (what prod runs)", sc, 262145);
    }
    {
        RopeScaling sc;  // the shape we just retired: yarn factor 2 over a 262144-trained artifact
        sc.type = RopeScalingType::YaRN;
        sc.factor = 2.0;
        sc.ext_factor = 1.0;
        sc.orig_ctx = 262144;
        report("yarn factor 2 (the retired 2x512k config)", sc, 262145);
    }
    return 0;
}
