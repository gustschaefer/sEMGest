/**
 * @file adc_sampler.c
 * @brief Aquisição ADC dirigida por esp_timer + task de processamento DSP.
 *
 *   esp_timer @ 4 kHz  --(notify)-->  acq_task  --(queue)-->  tx_task (USB)
 *
 *   - Sem delay() em lugar algum.
 *   - Sem chamadas pesadas (filtros, divisão) dentro do callback do timer:
 *     o callback apenas lê o ADC, acumula e notifica a task.
 */

#include "adc_sampler.h"
#include "dsp_filters.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "esp_adc/adc_oneshot.h"
#include "esp_timer.h"
#include "esp_err.h"

#include <string.h>
#include <stdbool.h>

// ============================================================================
//  Estado global do módulo (encapsulado neste arquivo)
// ============================================================================

static adc_oneshot_unit_handle_t  s_adc_handle = NULL;
static esp_timer_handle_t         s_sample_timer = NULL;

static QueueHandle_t              s_frame_queue = NULL;        // saída pra TX
static TaskHandle_t               s_acq_task_handle = NULL;    // task DSP

// Acumuladores para oversampling (acessados pelo callback do timer e
// consumidos pela task — usamos um par double-buffer + notificação).
static volatile uint32_t          s_accum[SEMG_NUM_CHANNELS];  // soma de 4 reads
static volatile uint8_t           s_accum_count = 0;           // 0..3
static volatile uint32_t          s_last_ts_us = 0;            // ts do último set

// Estados dos filtros (1 conjunto por canal)
static channel_filter_state_t     s_filt[SEMG_NUM_CHANNELS];

// ============================================================================
//  Callback do esp_timer  (roda em task dedicada do esp_timer, NÃO em ISR)
// ============================================================================
//
// Em ESP-IDF v5.x o ESP_TIMER_ISR foi removido para callbacks de usuário;
// o callback roda na "esp_timer task" com prioridade alta. Por isso:
//   - É seguro usar adc_oneshot_read (que pode dormir muito brevemente).
//   - NÃO usamos APIs *FromISR do FreeRTOS aqui.
//
// O callback se mantém o mais enxuto possível: lê os 4 canais, acumula,
// e a cada 4 disparos notifica a task de processamento DSP.

static void sample_timer_cb(void *arg)
{
    int raw;

    // Lê os 4 canais sequencialmente. Em ADC oneshot o tempo total
    // de 4 leituras é da ordem de poucas dezenas de us — confortável
    // dentro da janela de 250 us do timer.
    for (int i = 0; i < SEMG_NUM_CHANNELS; ++i) {
        if (adc_oneshot_read(s_adc_handle, SEMG_ADC_CHANNELS[i], &raw) == ESP_OK) {
            s_accum[i] += (uint32_t)raw;
        }
    }

    s_accum_count++;

    if (s_accum_count >= SEMG_OVERSAMPLE_FACTOR) {
        // Marca o timestamp do "instante" desta amostra de saída
        s_last_ts_us = (uint32_t)esp_timer_get_time();

        // Notifica a task DSP que há um conjunto pronto para processar.
        // xTaskNotifyGive é leve e seguro a partir de tasks (não-ISR).
        if (s_acq_task_handle) {
            xTaskNotifyGive(s_acq_task_handle);
        }
    }
}

// ============================================================================
//  Task de processamento DSP
// ============================================================================

static void acq_task(void *arg)
{
    semg_frame_t frame;

    for (;;) {
        // Aguarda notificação do callback do timer (sem delay, sem polling).
        // portMAX_DELAY = bloqueia indefinidamente até receber a notificação.
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        // Snapshot atômico dos acumuladores usando spinlock.
        // Necessário porque o callback do esp_timer roda em outra task
        // (a esp_timer task) e pode preemptar esta a qualquer momento.
        uint32_t local_accum[SEMG_NUM_CHANNELS];
        uint32_t local_ts;

        static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
        portENTER_CRITICAL(&s_mux);
        for (int i = 0; i < SEMG_NUM_CHANNELS; ++i) {
            local_accum[i] = s_accum[i];
            s_accum[i]     = 0;
        }
        local_ts          = s_last_ts_us;
        s_accum_count     = 0;
        portEXIT_CRITICAL(&s_mux);

        // Média do oversampling + remoção do offset DC nominal (~2048)
        // + filtragem em cadeia.
        frame.timestamp_us = local_ts;

        for (int i = 0; i < SEMG_NUM_CHANNELS; ++i) {
            float avg = (float)local_accum[i] / (float)SEMG_OVERSAMPLE_FACTOR;
            // Remove offset DC nominal de meio-fundo de escala (12 bits => 2048)
            // O HPF de 20 Hz cuida do resto do DC residual com ganho 0 em DC.
            float x = avg - 2048.0f;
            float y = dsp_filters_process(&s_filt[i], x);

            // Saturação para int16 (a faixa útil pós-filtros é << 32k)
            if (y >  32767.0f) y =  32767.0f;
            if (y < -32768.0f) y = -32768.0f;
            frame.ch[i] = (int16_t)y;
        }

        // Envia para a task de TX. Se a fila estiver cheia (USB engasgou),
        // descartamos a amostra mais antiga para não bloquear a aquisição.
        if (xQueueSend(s_frame_queue, &frame, 0) != pdTRUE) {
            semg_frame_t discard;
            xQueueReceive(s_frame_queue, &discard, 0);  // libera 1 espaço
            xQueueSend(s_frame_queue, &frame, 0);
        }
    }
}

// ============================================================================
//  Inicialização
// ============================================================================

static esp_err_t configure_adc(void)
{
    adc_oneshot_unit_init_cfg_t init_cfg = {
        .unit_id  = SEMG_ADC_UNIT,
        .ulp_mode = ADC_ULP_MODE_DISABLE,
    };
    esp_err_t err = adc_oneshot_new_unit(&init_cfg, &s_adc_handle);
    if (err != ESP_OK) return err;

    adc_oneshot_chan_cfg_t ch_cfg = {
        .atten    = SEMG_ADC_ATTEN,
        .bitwidth = SEMG_ADC_BITWIDTH,
    };
    for (int i = 0; i < SEMG_NUM_CHANNELS; ++i) {
        err = adc_oneshot_config_channel(s_adc_handle,
                                         SEMG_ADC_CHANNELS[i],
                                         &ch_cfg);
        if (err != ESP_OK) return err;
    }
    return ESP_OK;
}

esp_err_t adc_sampler_start(QueueHandle_t *out_queue)
{
    esp_err_t err;

    // 1) ADC
    err = configure_adc();
    if (err != ESP_OK) return err;

    // 2) Filtros
    dsp_filters_init(s_filt);

    // 3) Acumuladores
    memset((void*)s_accum, 0, sizeof(s_accum));
    s_accum_count = 0;

    // 4) Fila de frames
    s_frame_queue = xQueueCreate(ACQ_QUEUE_LENGTH, sizeof(semg_frame_t));
    if (!s_frame_queue) return ESP_ERR_NO_MEM;
    *out_queue = s_frame_queue;

    // 5) Task de processamento
    BaseType_t ok = xTaskCreatePinnedToCore(acq_task,
                                            "semg_acq",
                                            TASK_STACK_ACQ,
                                            NULL,
                                            TASK_PRIO_ACQ,
                                            &s_acq_task_handle,
                                            TASK_CORE_ACQ);
    if (ok != pdPASS) return ESP_ERR_NO_MEM;

    // 6) Timer periódico (callback em task do esp_timer)
    const esp_timer_create_args_t targs = {
        .callback        = &sample_timer_cb,
        .arg             = NULL,
        .dispatch_method = ESP_TIMER_TASK,   // *** v5.x: nunca ISR ***
        .name            = "semg_sample_tmr",
        .skip_unhandled_events = true,       // se atrasarmos, não acumula
    };
    err = esp_timer_create(&targs, &s_sample_timer);
    if (err != ESP_OK) return err;

    err = esp_timer_start_periodic(s_sample_timer, SEMG_TIMER_PERIOD_US);
    return err;
}
