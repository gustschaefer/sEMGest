/**
 * @file semg_config.h
 * @brief Configurações centrais do sistema de aquisição de sEMG
 *
 * Sistema: 4 canais sEMG @ 1 kHz com oversampling 4x, filtro passa-banda
 *          20–500 Hz e notch 60 Hz, transmissão binária via USB-CDC.
 *
 * Plataforma: ESP32-S3 SuperMini (ESP-IDF v5.5.4)
 */

#ifndef SEMG_CONFIG_H
#define SEMG_CONFIG_H

#include <stdint.h>
#include "esp_adc/adc_oneshot.h"

// ============================================================================
//  PARÂMETROS DE AQUISIÇÃO
// ============================================================================

#define SEMG_NUM_CHANNELS          4         // 4 canais sEMG independentes
#define SEMG_SAMPLE_RATE_HZ        1000      // taxa de amostragem efetiva
#define SEMG_OVERSAMPLE_FACTOR     4         // 4 leituras por amostra (média)

// Período do timer = 1 kHz / oversampling = 4 kHz por canal interno
// Mas como o ISR amostra TODOS os canais a cada disparo, mantemos 4 kHz
// e a média é feita a cada 4 disparos => 1 kHz efetivo por canal.
#define SEMG_TIMER_PERIOD_US       (1000000 / (SEMG_SAMPLE_RATE_HZ * SEMG_OVERSAMPLE_FACTOR))
                                            // = 250 us  (4 kHz interno)

// ============================================================================
//  MAPEAMENTO DE CANAIS ADC (ESP32-S3 SuperMini)
// ============================================================================
// ADC1 do ESP32-S3 é o recomendado (ADC2 conflita com Wi-Fi).
// Pinos GPIO escolhidos no SuperMini: GPIO1, GPIO2, GPIO3, GPIO4
//                                     ADC1_CH0, CH1, CH2, CH3
#define SEMG_ADC_UNIT              ADC_UNIT_1
#define SEMG_ADC_ATTEN             ADC_ATTEN_DB_12      // faixa ~0–3,1 V
#define SEMG_ADC_BITWIDTH          ADC_BITWIDTH_12      // 0–4095

static const adc_channel_t SEMG_ADC_CHANNELS[SEMG_NUM_CHANNELS] = {
    ADC_CHANNEL_0,   // GPIO1  -> Canal 1
    ADC_CHANNEL_1,   // GPIO2  -> Canal 2
    ADC_CHANNEL_2,   // GPIO3  -> Canal 3
    ADC_CHANNEL_3,   // GPIO4  -> Canal 4
};

// ============================================================================
//  PRIORIDADES E STACKS DAS TASKS
// ============================================================================
// Quanto maior o número, maior a prioridade no FreeRTOS.

#define TASK_PRIO_ACQ              20        // alta: processa amostras do ISR
#define TASK_PRIO_TX               10        // média: empacota e envia USB

#define TASK_STACK_ACQ             4096
#define TASK_STACK_TX              4096

// Núcleos: APP_CPU = 1, PRO_CPU = 0
#define TASK_CORE_ACQ              1
#define TASK_CORE_TX               0

// ============================================================================
//  FILAS
// ============================================================================
// Cada item da fila é um "frame" com as 4 amostras já filtradas (1 instante).
#define ACQ_QUEUE_LENGTH           128       // ~128 ms de buffer @ 1 kHz

// ============================================================================
//  PROTOCOLO BINÁRIO USB
// ============================================================================
// Frame (1 instante de tempo, 4 canais) = 14 bytes
//   [0]    SYNC1   = 0xAA
//   [1]    SYNC2   = 0x55
//   [2-5]  TIMESTAMP (uint32_t LE, microsegundos desde boot)
//   [6-7]  CH1 (int16_t LE, amostra filtrada)
//   [8-9]  CH2
//   [10-11] CH3
//   [12-13] CH4
//   ... seguido de byte de checksum XOR (1 byte)
// Total: 15 bytes por frame

#define PKT_SYNC_BYTE_1            0xAA
#define PKT_SYNC_BYTE_2            0x55
#define PKT_FRAME_SIZE             15        // bytes

// ============================================================================
//  ESTRUTURAS DE DADOS COMPARTILHADAS
// ============================================================================

/**
 * @brief Frame de uma amostra (1 instante, 4 canais filtrados)
 */
typedef struct {
    uint32_t timestamp_us;                     // microsegundos desde boot
    int16_t  ch[SEMG_NUM_CHANNELS];            // amostras já filtradas (centradas em 0)
} semg_frame_t;

#endif // SEMG_CONFIG_H
