/**
 * @file main.c
 * @brief Ponto de entrada do firmware sEMG.
 *
 * Sistema de aquisição de 4 canais sEMG @ 1 kHz com:
 *   - Oversampling 4x (timer @ 4 kHz, média de 4 leituras = 1 kHz efetivo)
 *   - Filtros DSP por canal: HPF 20 Hz, LPF 480 Hz, Notch 60 Hz
 *   - Transmissão binária via USB-CDC
 *
 * Arquitetura de tasks (FreeRTOS):
 *
 *   esp_timer (4 kHz)  ──notify──►  semg_acq task   ──queue──►  semg_tx task
 *      [callback]                   (prio 20, core1)            (prio 10, core0)
 *      lê ADC e acumula             média + filtros              empacota e
 *                                                                envia USB-CDC
 *
 * Nenhuma chamada de delay/sleep — toda sincronização é por notificações
 * ou bloqueio em fila.
 *
 * Plataforma: ESP32-S3 SuperMini  |  ESP-IDF v5.5.4
 */

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include <stddef.h>

#include "adc_sampler.h"
#include "usb_sender.h"

void app_main(void)
{
    QueueHandle_t frame_queue = NULL;

    // 1) Sobe a aquisição (cria task DSP e arma o timer de 4 kHz)
    ESP_ERROR_CHECK( adc_sampler_start(&frame_queue) );

    // 2) Sobe a transmissão USB consumindo da mesma fila
    ESP_ERROR_CHECK( usb_sender_start(frame_queue) );

    // app_main pode encerrar — todas as funcionalidades estão em tasks.
    // (Não fazemos vTaskDelete(NULL) porque o IDF recicla a main task
    //  automaticamente quando ela retorna.)
}
