# Guia de Uso do Simulador — Terminal

## Instalacao

```bash
cd simulator
pip install -r requirements.txt
```

## Comandos Rapidos

```bash
# Demo interativo (segure tecla = gesto, solte = repouso)
python main.py --mode demo

# Sintetico (auto-cicla gestos)
python main.py --mode synthetic

# Teclado (pressione 0-6 para trocar gesto)
python main.py --mode keyboard

# NinaPro com SVM treinado
python main.py --mode ninapro --data-path data/ninapro/1000116/s1/ --model models/svm_model.joblib

# Dados proprios do ESP32 (sem filtro digital)
python main.py --mode ninapro --data-path data/custom/s1/ --no-filter --n-channels 4
```

## Outputs Esperados

### Startup

```
$ python main.py --mode ninapro --data-path data/ninapro/1000116/s1/ --model models/svm_model.joblib

Starting EMG Gesture Simulator
  Mode: ninapro
  Features: TD4
  Channels: 8
  Sample rate: 200 Hz
  Filter: ON (20-99 Hz)
  Classifier: SVM-RBF
  Window: 1280x720
```

### Janela do Simulador

```
+----------------------------------------------------------+
|  Confianca: 92.3%            Modo: ninapro | SVM-RBF |   |
|  Latencia: 0.3ms             TD4 | FPS: 60              |
|  Punho Fechado                                           |
|  Real: Punho Fechado [OK]   <-- verde se correto         |
|                                                          |
|              [Mao 3D protetica]                          |
|           (rotacione com mouse drag)                     |
|                                                          |
|  * Polegar                                               |
|  * Indicador                                             |
|  * Medio                                                 |
|  * Anelar                                                |
|  * Minimo                                                |
+----------------------------------------------------------+
|  Ch1 ~~~~~~~~~~~~~~~~~~~~  |  [||]  Ch1                  |
|  Ch2 ~~~~~~~~~~~~~~~~~~~~  |  [||]  Ch2                  |
|  Ch3 ~~~~~~~~~~~~~~~~~~~~  |  [||]  Ch3                  |
|  Ch4 ~~~~~~~~~~~~~~~~~~~~  |  [||]  Ch4                  |
|  (EMG waveforms)           |  (RMS bars)                 |
+----------------------------------------------------------+
```

### Modo Headless

```
$ python main.py --mode synthetic --headless --features td4

Starting EMG Gesture Simulator
  Mode: synthetic
  Features: TD4
  Channels: 4
  Sample rate: 1000 Hz
  Filter: ON (20-400 Hz)
  Classifier: Dummy (RMS)
  Window: 1280x720

[    Punho Fechado] conf=0.87  lat=0.2ms  rms=[0.28 0.26 0.03 0.05]
[    Punho Fechado] conf=0.85  lat=0.1ms  rms=[0.27 0.25 0.04 0.04]
[         Repouso] conf=0.95  lat=0.1ms  rms=[0.02 0.01 0.02 0.01]
[      Mao Aberta] conf=0.82  lat=0.2ms  rms=[0.03 0.03 0.27 0.24]
```

## Teclas

| Tecla      | Acao                            |
| ---------- | ------------------------------- |
| 0-6        | Seleciona gesto (keyboard/demo) |
| ESC        | Sair                            |
| Mouse drag | Rotacionar mao 3D               |

## Flags CLI

| Flag               | Descricao                           | Default                 |
| ------------------ | ----------------------------------- | ----------------------- |
| `--mode`           | synthetic, keyboard, demo, ninapro  | synthetic               |
| `--features`       | td4, td9                            | td4                     |
| `--model`          | Caminho do .joblib treinado         | (Dummy)                 |
| `--data-path`      | Diretorio do sujeito NinaPro/custom | —                       |
| `--n-channels`     | 4 ou 8                              | 8 (ninapro), 4 (outros) |
| `--no-filter`      | Desabilita filtro digital (ESP32)   | filtro ON               |
| `--classifier`     | svm, lda, rf (label para HUD)       | svm                     |
| `--headless`       | Sem GUI, saida no terminal          | OFF                     |
| `--width/--height` | Resolucao da janela                 | 1280x720                |
| `--fps`            | FPS alvo                            | 60                      |
| `--generate-emg`   | Keyboard: gera EMG sintetico        | OFF                     |

## Treinamento de Modelos

```bash
# Via notebook (recomendado):
jupyter lab notebooks/01_model_training_evaluation.ipynb

# Via CLI (rapido):
python tools/train_dummy_model.py --features td4 --classifier svm --output models/svm_td4.joblib
python tools/train_dummy_model.py --features td4 --classifier rf --output models/rf_td4.joblib
python tools/train_dummy_model.py --features td4 --classifier lda --output models/lda_td4.joblib
```

## Coleta de Dados (ESP32)

```bash
cd firmware

# Listar portas
python coletor_serial.py --listar-portas

# Coletar todos os gestos de um sujeito
python coletor_serial.py --porta /dev/cu.usbserial-0001 --todos-gestos --sujeito s1
```

## Notebooks

| Notebook                       | Conteudo                                   |
| ------------------------------ | ------------------------------------------ |
| `01_model_training_evaluation` | Treina SVM/LDA/RF, grid search, 10-fold CV |
| `02_ad_hoc_testing`            | Teste rapido de modelo com visualizacao    |
| `03_documentacao_modelos`      | Documentacao completa dos resultados       |
| `04_documentacao_simulador`    | Arquitetura e design do simulador          |
| `05_exploracao_dados`          | Visualizacao exploratoria do dataset       |

## Testes

```bash
python -m pytest simulator/tests/ -v
```
