/**
 * @file usb_sender.h
 * @brief Empacota frames sEMG e envia via USB-CDC (Serial/JTAG)
 */

#ifndef USB_SENDER_H
#define USB_SENDER_H

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "esp_err.h"

/**
 * @brief Inicializa USB-CDC e cria a task de transmissão.
 * @param in_queue  Fila de entrada (frames produzidos pelo adc_sampler).
 */
esp_err_t usb_sender_start(QueueHandle_t in_queue);

#endif // USB_SENDER_H
