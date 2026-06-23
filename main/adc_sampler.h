/**
 * @file adc_sampler.h
 * @brief Aquisição de 4 canais sEMG via ADC1 do ESP32-S3
 *
 * Estratégia:
 *   1. Um esp_timer dispara a cada 250 us (4 kHz interno = 4x oversampling).
 *   2. Cada disparo lê os 4 canais e acumula em buffers de média.
 *   3. A cada 4 disparos (= 1 ms = 1 kHz efetivo) a média é aplicada,
 *      filtrada (HPF/LPF/Notch) e enfileirada para a task de TX.
 *
 * O processamento (média + filtros) é feito em uma TASK acordada via
 * notificação a partir do callback do esp_timer (que roda em sua própria
 * task de alta prioridade), NUNCA em ISR de fato — em conformidade com
 * o ESP-IDF v5.x onde ESP_TIMER_ISR foi removido.
 */

#ifndef ADC_SAMPLER_H
#define ADC_SAMPLER_H

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "semg_config.h"

/**
 * @brief Inicializa ADC, filtros, fila e cria a task de aquisição.
 *
 * @param[out] out_queue  Fila de saída por onde os frames filtrados saem.
 *                        A task de TX deve consumir desta fila.
 * @return ESP_OK se sucesso.
 */
esp_err_t adc_sampler_start(QueueHandle_t *out_queue);

#endif // ADC_SAMPLER_H
