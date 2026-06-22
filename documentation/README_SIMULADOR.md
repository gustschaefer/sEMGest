# EMG Gesture Simulator — Gemeo Digital

Real-time EMG gesture classification simulator with 3D prosthetic hand visualization.
Supports multiple classifiers (SVM, LDA, Random Forest), TD4/TD9 feature sets,
and NinaPro DB5 dataset playback.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Auto-cycling synthetic demo (default)
python simulator/main.py

# Keyboard control (keys 0-6)
python simulator/main.py --mode keyboard

# NinaPro replay with trained model
python simulator/main.py --mode ninapro --data-path simulator/data/ninapro/1000116/s1/ \
    --model simulator/models/svm_td4_8ch.joblib
```

## Modes

| Mode | Description | Command |
|------|-------------|---------|
| `synthetic` | Auto-cycles through 7 gestures with generated EMG | `--mode synthetic` |
| `keyboard` | Keys 0-6 select gesture directly | `--mode keyboard` |
| `keyboard + EMG` | Keyboard selects gesture, generates EMG through pipeline | `--mode keyboard --generate-emg` |
| `demo` | Hold key = gesture, release = rest (no pipeline) | `--mode demo` |
| `ninapro` | Replays NinaPro DB5 at native 200 Hz with ground truth display | `--mode ninapro --data-path <path>` |
| Headless | No GUI, prints results to stdout | Add `--headless` |

### Interacao 3D

- **Rotacao da mao**: clique e arraste com o mouse em qualquer direcao
- **Dedos coloridos**: polegar (azul), indicador (verde), medio (branco), anelar (laranja), minimo (vermelho)
- **Ground truth (NinaPro)**: mostra o gesto real vs previsto com indicador verde [OK] / vermelho [ERRO]

## Gestures

| Key | ID | Name (PT) | NinaPro DB5 Mapping |
|-----|-----|-----------|---------------------|
| 0 | REST | Repouso | Stimulus 0 (any exercise) |
| 1 | FIST | Punho Fechado | E2, stimulus 6 |
| 2 | OPEN_HAND | Mao Aberta | E2, stimulus 8 |
| 3 | PINCH | Pinca | E3, stimulus 14 |
| 4 | POINT | Apontar | E2, stimulus 7 |
| 5 | THUMBS_UP | Polegar Cima | E2, stimulus 1 |
| 6 | FINGER_ABDUCTION | Abducao Dedos | E2, stimulus 5 |

## Feature Sets

### TD4 (default, recommended)
4 features per channel from Phinyomark, Khushaba & Scheme 2018:
- **MFL** — Maximum Fractal Length
- **MSR** — Mean value of Square Root
- **WAMP** — Willison Amplitude
- **LS** — L-Scale (2nd L-moment)

Optimized for low sampling rate wearable sensors (~200 Hz).
Feature vector: 4 features x N channels.

### TD9
14 features per channel (extended set):
MAV, WL, ZC, SSC, RMS, AR1-6, MFL, MSR, WAMP

```bash
# Use TD9 instead of TD4
python simulator/main.py --features td9
```

## Classifiers

All three classifiers are trained via Jupyter notebooks and saved as `.joblib` files.
The simulator auto-detects the classifier type from the model file.

| Classifier | Description | Typical Accuracy |
|------------|-------------|------------------|
| SVM-RBF | Support Vector Machine with RBF kernel (C=25, gamma=0.5) | 90-96% |
| LDA | Linear Discriminant Analysis | 85-92% |
| Random Forest | 100 decision trees | 88-95% |

```bash
# Load a specific model
python simulator/main.py --model simulator/models/svm_td4_8ch.joblib
python simulator/main.py --model simulator/models/lda_td4_8ch.joblib
python simulator/main.py --model simulator/models/rf_td4_8ch.joblib
```

Without `--model`, the simulator uses a dummy RMS-distance classifier (no training needed).

## Training Models

### Jupyter Notebooks (recommended)

```bash
pip install jupyterlab matplotlib seaborn
cd simulator
jupyter lab notebooks/
```

- **`01_model_training_evaluation.ipynb`** — Trains SVM/LDA/RF on NinaPro DB5 data, generates confusion matrices, accuracy comparisons, and thesis-quality figures
- **`02_ad_hoc_testing.ipynb`** — Quick model testing with visualization

### CLI Tool (quick)

```bash
python simulator/tools/train_dummy_model.py \
    --output simulator/models/svm_td4.joblib \
    --features td4 \
    --classifier svm \
    --n-samples 200
```

## NinaPro DB5 Setup

1. Download from [Zenodo](https://zenodo.org/records/1000116) (~200 MB)
2. Extract to `simulator/data/ninapro/1000116/`
3. Structure should be:
   ```
   simulator/data/ninapro/1000116/
       s1/
           S1_E1_A1.mat
           S1_E2_A1.mat
           S1_E3_A1.mat
       s2/
           ...
       s10/
   ```
4. Run: `python simulator/main.py --mode ninapro --data-path simulator/data/ninapro/1000116/s1/`

The simulator uses exercises E2 and E3, mapping their stimuli to the 7 gestures above.

## CLI Reference

```
python simulator/main.py [OPTIONS]

Options:
  --mode {synthetic,keyboard,ninapro,demo}  Input mode (default: synthetic)
  --no-filter                              Disable digital filter (when hardware already filters)
  --features {td4,td9}                  Feature set (default: td4)
  --classifier {svm,lda,rf}             Classifier label for display (default: svm)
  --model PATH                          Path to trained .joblib model
  --data-path PATH                      NinaPro subject directory (ninapro mode)
  --n-channels N                        EMG channels: 4 or 8 (default: 8 for ninapro, 4 otherwise)
  --generate-emg                        Keyboard mode: route through EMG pipeline
  --headless                            No GUI, print results to stdout
  --width N                             Window width (default: 1280)
  --height N                            Window height (default: 720)
  --fps N                               Target FPS (default: 60)
```

## Architecture

```
Input Sources                    Pipeline                         Visualization
--------------                   --------                         -------------
SyntheticSource ─┐
KeyboardSource  ─┤─→ RingBuffer → Bandpass Filter → Windowing    Hand3DRenderer
NinaProSource   ─┘       │           (20-450 Hz)     (256ms/25%)   EMGWaveformPlot
                         │                                ↓        MuscleActivationBars
                         │              TD4/TD9 Feature Extraction  HUD
                         │                                ↓
                         │              SVM / LDA / RF Classifier
                         │                                ↓
                         └─────────── GestureResult ──────────→
```

## File Structure

```
simulator/
├── main.py                 # CLI entry point
├── config.py               # SimConfig dataclass
├── requirements.txt        # Dependencies
├── README.md               # This file
├── core/
│   ├── types.py            # EMGWindow, GestureResult
│   ├── buffer.py           # RingBuffer (circular buffer)
│   ├── features.py         # TD4Extractor, TD9Extractor, factory
│   ├── processor.py        # SignalProcessor (filter + windowing)
│   ├── classifier.py       # SklearnClassifier, DummyClassifier
│   └── pipeline.py         # GesturePipeline (orchestrator)
├── input/
│   ├── base.py             # InputSource ABC
│   ├── synthetic.py        # Auto-cycling synthetic EMG
│   ├── keyboard.py         # Keyboard gesture control
│   └── ninapro.py          # NinaPro DB5 loader + replay
├── data/
│   ├── gestures.py         # Gesture enum, poses, NinaPro mapping
│   └── emg_profiles.py     # Activation profiles (4ch + 8ch)
├── viz/
│   ├── app.py              # SimulatorApp (main loop)
│   ├── hand.py             # 3D prosthetic hand (OpenGL)
│   ├── emg_plot.py         # Scrolling EMG waveforms
│   ├── muscle_bars.py      # RMS activation bars
│   └── hud.py              # Text overlay (HUD)
├── models/
│   └── *.joblib            # Trained classifier models
├── notebooks/
│   ├── utils.py            # Shared notebook utilities
│   ├── 01_model_training_evaluation.ipynb
│   └── 02_ad_hoc_testing.ipynb
├── tools/
│   └── train_dummy_model.py  # CLI model trainer
└── tests/
    ├── test_buffer.py
    ├── test_features.py
    ├── test_td4.py
    └── test_pipeline.py
```

## Signal Processing Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Sample rate | 1000 Hz (simulator), 200 Hz (NinaPro native) | NinaPro upsampled to 1kHz |
| Bandpass filter | 20-450 Hz, Butterworth order 4 | IIR for real-time |
| Window length | 256 ms | Balance accuracy vs. latency |
| Overlap | 75% (phi_o=0.25) | Step = 64 ms (per Mendes Jr. 2023) |
| Max latency target | < 300 ms | Per prosthetics literature |
