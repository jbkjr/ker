#ifndef KER_RT_ROUND_H
#define KER_RT_ROUND_H

/* Rounding to odd: how the runtime and the device plug-ins store a wide number
 * in a narrow float with one rounding. A value rounded to odd here and then to
 * nearest-even in a format with at least two fewer significand bits is the
 * correctly rounded result. `src/tensor/engine.rs` has the same two functions
 * for the evaluator. */

#include <math.h>
#include <stdint.h>
#include <string.h>

/* f64 -> f32: truncate toward zero and set the last bit when inexact. */
static inline float ker_f64_to_f32_round_odd(double x) {
    float t = (float)x;
    if (!isfinite(x) || (double)t == x) return t;
    uint32_t bits;
    memcpy(&bits, &t, sizeof bits);
    if (fabs((double)t) > fabs(x)) bits -= 1u; /* Inf steps to FLT_MAX */
    bits |= 1u;
    memcpy(&t, &bits, sizeof t);
    return t;
}

/* i64 -> f64: exact below 2^53, else the top 53 bits with the last one set
 * when a bit was dropped. */
static inline double ker_i64_to_f64_round_odd(int64_t x) {
    uint64_t u = x < 0 ? (uint64_t)(-(x + 1)) + 1u : (uint64_t)x;
    if (u < (1ULL << 53)) return (double)x;
    int shift = 0;
    uint64_t dropped = 0u;
    while (u >= (1ULL << 53)) {
        dropped |= u & 1u;
        u >>= 1;
        shift++;
    }
    double d = ldexp((double)(u | dropped), shift);
    return x < 0 ? -d : d;
}

#endif /* KER_RT_ROUND_H */
