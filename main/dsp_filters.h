/**
 * @file dsp_filters.h
 * @brief Filtros IIR Biquad para sEMG @ 1 kHz
 *
 * Cadeia por canal:
 *   x[n] -> [HPF 20 Hz] -> [LPF 500 Hz] -> [Notch 60 Hz] -> y[n]
 *
 * Implementação: Biquad Direct Form II Transposed (boa estabilidade
 * numérica em ponto flutuante).
 */

#ifndef DSP_FILTERS_H
#define DSP_FILTERS_H

#include <stdint.h>
#include "semg_config.h"

/**
 * @brief Estado interno de um único biquad (1 estágio).
 *        Coeficientes são compartilhados entre canais (constantes globais);
 *        apenas as variáveis de estado z1/z2 são por canal.
 */
typedef struct {
    float z1;
    float z2;
} biquad_state_t;

/**
 * @brief Estado completo da cadeia de filtros para 1 canal.
 */
typedef struct {
    biquad_state_t hpf;     // passa-alta 20 Hz
    biquad_state_t lpf;     // passa-baixa 500 Hz
    biquad_state_t notch;   // notch 60 Hz
} channel_filter_state_t;

/**
 * @brief Inicializa (zera) o estado dos filtros para todos os canais.
 */
void dsp_filters_init(channel_filter_state_t states[SEMG_NUM_CHANNELS]);

/**
 * @brief Processa uma amostra através da cadeia HPF->LPF->Notch.
 *
 * @param state  Estado do canal (modificado in-place)
 * @param x      Amostra de entrada (centrada em ~0, em "contagens" do ADC)
 * @return       Amostra filtrada
 */
float dsp_filters_process(channel_filter_state_t *state, float x);

#endif // DSP_FILTERS_H
