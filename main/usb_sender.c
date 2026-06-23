/**
 * @file usb_sender.c
 * @brief Task que consome frames da fila e transmite por USB-CDC.
 *
 * Protocolo binário (15 bytes por frame):
 *   [0]    SYNC1   = 0xAA
 *   [1]    SYNC2   = 0x55
 *   [2..5] timestamp_us  (uint32 LE)
 *   [6..7] CH1   (int16 LE)
 *   [8..9] CH2
 *   [10..11] CH3
 *   [12..13] CH4
 *   [14]   checksum XOR (de bytes [2..13])
 *
 * Throughput @ 1 kHz: 15 kB/s — confortável para USB-CDC.
 *
 * IMPORTANTE: o console de logs deve estar desabilitado no sdkconfig
 * (ver sdkconfig.defaults), caso contrário caracteres ASCII de log se
 * misturam ao stream binário e corrompem a sincronização.
 */

#include "usb_sender.h"
#include "semg_config.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "driver/usb_serial_jtag.h"
#include <string.h>

static QueueHandle_t s_in_queue = NULL;

// ----------------------------------------------------------------------------
//  Empacotamento de 1 frame em buffer little-endian
// ----------------------------------------------------------------------------

static inline void pack_frame(const semg_frame_t *f, uint8_t out[PKT_FRAME_SIZE])
{
    out[0] = PKT_SYNC_BYTE_1;
    out[1] = PKT_SYNC_BYTE_2;

    // timestamp LE
    out[2] = (uint8_t)(f->timestamp_us       & 0xFF);
    out[3] = (uint8_t)((f->timestamp_us >> 8)  & 0xFF);
    out[4] = (uint8_t)((f->timestamp_us >> 16) & 0xFF);
    out[5] = (uint8_t)((f->timestamp_us >> 24) & 0xFF);

    // canais LE (int16)
    int idx = 6;
    for (int c = 0; c < SEMG_NUM_CHANNELS; ++c) {
        uint16_t v = (uint16_t)f->ch[c];
        out[idx++] = (uint8_t)(v       & 0xFF);
        out[idx++] = (uint8_t)((v >> 8) & 0xFF);
    }

    // XOR checksum dos bytes 2..13
    uint8_t cks = 0;
    for (int i = 2; i < PKT_FRAME_SIZE - 1; ++i) cks ^= out[i];
    out[PKT_FRAME_SIZE - 1] = cks;
}

// ----------------------------------------------------------------------------
//  Task de transmissão
// ----------------------------------------------------------------------------

static void tx_task(void *arg)
{
    semg_frame_t  frame;
    uint8_t       pkt[PKT_FRAME_SIZE];

    // Buffer de agregação: junta vários frames antes de chamar write,
    // para reduzir overhead de syscall USB-CDC. 32 frames = 480 bytes.
    enum { AGG = 32 };
    uint8_t  agg_buf[AGG * PKT_FRAME_SIZE];
    int      agg_count = 0;

    for (;;) {
        // Bloqueia esperando o próximo frame da aquisição.
        if (xQueueReceive(s_in_queue, &frame, portMAX_DELAY) == pdTRUE) {
            pack_frame(&frame, pkt);
            memcpy(&agg_buf[agg_count * PKT_FRAME_SIZE], pkt, PKT_FRAME_SIZE);
            agg_count++;

            // Flush quando o agregador encher OU quando a fila esvaziar
            // (uxQueueMessagesWaiting == 0 sinaliza "não há nada
            // imediatamente disponível, melhor mandar agora").
            if (agg_count >= AGG ||
                uxQueueMessagesWaiting(s_in_queue) == 0)
            {
                // Timeout pequeno mas não-zero: se host estiver lento,
                // bloqueamos brevemente em vez de descartar dados.
                usb_serial_jtag_write_bytes(agg_buf,
                                            agg_count * PKT_FRAME_SIZE,
                                            pdMS_TO_TICKS(20));
                agg_count = 0;
            }
        }
    }
}

// ----------------------------------------------------------------------------
//  Inicialização
// ----------------------------------------------------------------------------

esp_err_t usb_sender_start(QueueHandle_t in_queue)
{
    if (!in_queue) return ESP_ERR_INVALID_ARG;
    s_in_queue = in_queue;

    // Driver USB-CDC (Serial/JTAG). Buffers TX/RX generosos.
    usb_serial_jtag_driver_config_t cfg = {
        .tx_buffer_size = 2048,
        .rx_buffer_size = 256,
    };
    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK) return err;

    BaseType_t ok = xTaskCreatePinnedToCore(tx_task,
                                            "semg_tx",
                                            TASK_STACK_TX,
                                            NULL,
                                            TASK_PRIO_TX,
                                            NULL,
                                            TASK_CORE_TX);
    return (ok == pdPASS) ? ESP_OK : ESP_ERR_NO_MEM;
}
