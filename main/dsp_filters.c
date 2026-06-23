/**
 * @file dsp_filters.c
 * @brief Implementação de filtros IIR Biquad (Direct Form II Transposed).
 *
 * Coeficientes calculados pela cookbook de Robert Bristow-Johnson, todos
 * normalizados em a0=1. Equação de diferença:
 *     y[n] = b0*x[n] + z1[n-1]
 *     z1[n] = b1*x[n] - a1*y[n] + z2[n-1]
 *     z2[n] = b2*x[n] - a2*y[n]
 *
 * Esta forma é numericamente mais estável que a Direct Form I para float32
 * em sinais com componente DC residual — relevante porque o sinal sEMG bruto
 * vem do ADC com offset ~2048 e o HPF de 20 Hz precisa removê-lo limpo.
 */

#include "dsp_filters.h"
#include <string.h>

// ============================================================================
//  COEFICIENTES (Fs = 1000 Hz)
// ============================================================================

// HPF Butterworth 2a ordem @ 20 Hz, Q = 0.7071
#define HPF_B0   ( 0.9149684298f)
#define HPF_B1   (-1.8299368595f)
#define HPF_B2   ( 0.9149684298f)
#define HPF_A1   (-1.8226935022f)
#define HPF_A2   ( 0.8371802169f)

// LPF Butterworth 2a ordem @ 480 Hz, Q = 0.7071
// Obs.: usamos 480 Hz (não 500) para garantir margem do Nyquist (500 Hz @ Fs=1k)
#define LPF_B0   ( 0.9149684298f)
#define LPF_B1   ( 1.8299368595f)
#define LPF_B2   ( 0.9149684298f)
#define LPF_A1   ( 1.8226935022f)
#define LPF_A2   ( 0.8371802169f)

// Notch @ 60 Hz, Q = 30
#define NOTCH_B0 ( 0.9939020045f)
#define NOTCH_B1 (-1.8482134261f)
#define NOTCH_B2 ( 0.9939020045f)
#define NOTCH_A1 (-1.8482134261f)
#define NOTCH_A2 ( 0.9878040090f)

// ============================================================================
//  Núcleo do biquad (Direct Form II Transposed)
// ============================================================================

static inline float biquad_df2t(biquad_state_t *s,
                                float x,
                                float b0, float b1, float b2,
                                float a1, float a2)
{
    float y = b0 * x + s->z1;
    s->z1   = b1 * x - a1 * y + s->z2;
    s->z2   = b2 * x - a2 * y;
    return y;
}

// ============================================================================
//  API pública
// ============================================================================

void dsp_filters_init(channel_filter_state_t states[SEMG_NUM_CHANNELS])
{
    // Zera todo o estado — os filtros começam quietos.
    memset(states, 0, sizeof(channel_filter_state_t) * SEMG_NUM_CHANNELS);
}

float dsp_filters_process(channel_filter_state_t *st, float x)
{
    // Cadeia: HPF -> LPF -> Notch
    float y;
    y = biquad_df2t(&st->hpf,   x, HPF_B0,   HPF_B1,   HPF_B2,   HPF_A1,   HPF_A2);
    y = biquad_df2t(&st->lpf,   y, LPF_B0,   LPF_B1,   LPF_B2,   LPF_A1,   LPF_A2);
    y = biquad_df2t(&st->notch, y, NOTCH_B0, NOTCH_B1, NOTCH_B2, NOTCH_A1, NOTCH_A2);
    return y;
}
