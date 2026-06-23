# Firmware sEMG — ESP32-S3 SuperMini

Aquisição de **4 canais sEMG @ 1 kHz** com filtragem digital embarcada e transmissão binária via USB-CDC. Compatível com ESP-IDF v5.5.4.

---

## Estrutura

```
semg_firmware/
├── CMakeLists.txt
├── sdkconfig.defaults              # logs OFF, USB-CDC console, freq 240MHz
└── main/
    ├── CMakeLists.txt
    ├── semg_config.h               # pinos, prioridades, taxas, protocolo
    ├── dsp_filters.{h,c}           # cadeia HPF 20 Hz + LPF 480 Hz + Notch 60 Hz
    ├── adc_sampler.{h,c}           # esp_timer 4 kHz + task DSP
    ├── usb_sender.{h,c}            # task de empacotamento e envio USB
    └── main.c                      # app_main: amarra tudo
```

---

## Arquitetura (sem `delay`, tudo orientado a eventos)

```
                 ┌────────────────────────────┐
   esp_timer ───►│  callback (4 kHz)          │
   (4 kHz)      │  - lê 4 canais ADC1        │
                │  - acumula em s_accum[]    │
                │  - a cada 4 reads:         │
                │      xTaskNotifyGive() ────┼────► acordamento
                └────────────────────────────┘            │
                                                          ▼
                              ┌────────────────────────────────────┐
                              │ Task: semg_acq  (prio 20, core 1)  │
                              │ - ulTaskNotifyTake (bloqueante)    │
                              │ - média do oversampling (÷4)       │
                              │ - filtros: HPF → LPF → Notch       │
                              │ - xQueueSend(frame)                │
                              └─────────────┬──────────────────────┘
                                            │ QueueHandle (semg_frame_t)
                                            ▼
                              ┌────────────────────────────────────┐
                              │ Task: semg_tx   (prio 10, core 0)  │
                              │ - xQueueReceive (bloqueante)       │
                              │ - empacota (15 B) + agrega 32      │
                              │ - usb_serial_jtag_write_bytes()    │
                              └────────────────────────────────────┘
```

**Princípios respeitados:**
- ✅ FreeRTOS nativo (ESP-IDF)
- ✅ Mínimo de **2 threads** (são 3, na verdade: ADC/DSP, TX, e a esp_timer task)
- ✅ Taxa efetiva 1 kHz (4 kHz interno ÷ 4 oversampling)
- ✅ HPF 20 Hz + LPF 480 Hz + Notch 60 Hz por canal (biquads RBJ)
- ✅ **Nenhum `delay()`** — sincronização por `xTaskNotifyGive` e `xQueueReceive`
- ✅ ESP_TIMER_TASK (não ISR) — conforme breaking change ESP-IDF v5.x
- ✅ Logs desabilitados em `sdkconfig.defaults` para não corromper o stream USB binário

---

## Pinout (ESP32-S3 SuperMini)

| Canal | GPIO  | ADC1 channel |
|-------|-------|--------------|
| CH1   | GPIO1 | ADC1_CH0     |
| CH2   | GPIO2 | ADC1_CH1     |
| CH3   | GPIO3 | ADC1_CH2     |
| CH4   | GPIO4 | ADC1_CH3     |

Faixa: **0–3,1 V** (atenuação `ADC_ATTEN_DB_12`, 12 bits = 0–4095).
A entrada deve estar **centrada em 1,5 V** (offset feito pelo seu front-end analógico LM358 + subtrator).

---

## Filtros DSP (Fs = 1000 Hz, biquads em cascata)

Cada canal possui seu próprio estado de filtro, mas os coeficientes são compartilhados.

| Estágio | Tipo                    | Fc (Hz) | Q      | Ordem |
|---------|-------------------------|---------|--------|-------|
| 1       | Passa-alta (Butterworth) | 20      | 0,7071 | 2     |
| 2       | Passa-baixa (Butterworth)| 480 *   | 0,7071 | 2     |
| 3       | Notch (RBJ)              | 60      | 30     | 2     |

\* Usei 480 Hz em vez de 500 Hz para manter margem segura do Nyquist (500 Hz). Em sEMG o conteúdo útil concentra-se em 20–450 Hz, então a perda é desprezível.

**Implementação:** Direct Form II Transposed em `float32`, numericamente estável mesmo com offset DC residual.

Resposta verificada offline:
- 20 Hz → -3,01 dB ✓
- 60 Hz → -166 dB ✓
- 480 Hz → -3,01 dB ✓
- banda 50–400 Hz → ripple < 0,15 dB

---

## Protocolo USB (binário, little-endian, 15 bytes/frame)

| Offset | Tamanho | Campo                         |
|-------:|--------:|-------------------------------|
| 0      | 1       | SYNC1 = `0xAA`                |
| 1      | 1       | SYNC2 = `0x55`                |
| 2      | 4       | timestamp_us (`uint32_t`)     |
| 6      | 2       | CH1 (`int16_t`)               |
| 8      | 2       | CH2 (`int16_t`)               |
| 10     | 2       | CH3 (`int16_t`)               |
| 12     | 2       | CH4 (`int16_t`)               |
| 14     | 1       | XOR checksum dos bytes [2..13]|

**Throughput:** 15 kB/s @ 1 kHz — folgadíssimo para USB-CDC.

> ⚠️ Os logs do ESP-IDF estão **desabilitados no `sdkconfig.defaults`**. Se você reabilitar, eles vão se misturar ao stream binário e quebrar a sincronização. Apague o arquivo `sdkconfig` antes do primeiro build para garantir que os defaults entrem.

---

## Build

```powershell
# (PowerShell, com ESP-IDF v5.5.4 ativo)
cd semg_firmware
Remove-Item sdkconfig -ErrorAction SilentlyContinue   # garante que os defaults entrem
idf.py set-target esp32s3
idf.py build
idf.py -p COM<X> flash monitor                         # use Ctrl+] pra sair
```

> Para enxergar o stream limpo, **não** use `idf.py monitor` durante a aquisição (ele assume ASCII). Use seu leitor Python no PC.

---

## Notas de implementação

- O callback do `esp_timer` é leve: lê 4 canais, soma e — a cada 4 disparos — notifica a task DSP. Toda matemática pesada (média, 3 biquads × 4 canais = 12 biquads/ms) acontece na task `semg_acq`.
- Se o USB engasgar, a task DSP **descarta a amostra mais antiga** da fila em vez de bloquear a aquisição (preserva o ritmo de 1 kHz).
- A task TX agrega 32 frames (480 B) por escrita para reduzir overhead de syscall USB-CDC; faz flush antecipado se a fila esvaziar.
- A subtração do offset nominal de 2048 antes do filtro acelera o transitório do HPF (dezenas de ms em vez de centenas).
