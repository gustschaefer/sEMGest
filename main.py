"""EMG Gesture Simulator — Entry point.

Usage:
    python simulator/main.py --mode synthetic              # Auto-cycling demo
    python simulator/main.py --mode keyboard               # Direct gesture control
    python simulator/main.py --mode keyboard --generate-emg  # Keyboard -> EMG -> pipeline
    python simulator/main.py --mode ninapro --data-path /path/to/DB5/s1/
    python simulator/main.py --mode synthetic --headless    # No GUI, pipeline speed test
    python simulator/main.py --mode synthetic --features td9 --model models/svm_td9.joblib

    # NinaPro-trained model (8 channels @ 200 Hz, digital filter ON):
    python simulator/main.py --mode ninapro --dataset ninapro \\
        --data-path simulator/data/ninapro/1000116/s1/ \\
        --model simulator/models/svm_model.joblib

    # TCC-own-dataset model with the ESP32 hardware (4 ch @ 1 kHz, no digital filter):
    python simulator/main.py --mode hardware --port /dev/tty.usbserial-XXXX \\
        --model simulator/models/tcc_p1_svm.joblib
"""
# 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
import argparse
import sys
from pathlib import Path

# Add parent dir to path so 'simulator' package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator.config import SimConfig
from simulator.viz.app import SimulatorApp


# Preset per acquisition source. Each preset locks down the parameters that
# must match between the trained model and the runtime pipeline.
DATASET_PRESETS = {
    "ninapro": {
        "n_channels": 8,
        "sample_rate": 200,
        "filter_enabled": True,
        "feature_set": "td4",
    },
    "tcc": {
        "n_channels": 4,
        "sample_rate": 1000,
        "filter_enabled": False,  # Sallen-Key analog filter (cap-metodologia §Filtragem)
        "feature_set": "td4",
    },
}


def _peek_bundle_metadata(model_path: str) -> dict:
    """Read sample_rate, n_channels, filter_enabled, feature_set, dataset_name
    from a .joblib bundle without instantiating the model.
    Returns {} if the file is missing or the keys are absent.
    """
    if not model_path:
        return {}
    p = Path(model_path)
    if not p.exists():
        return {}
    try:
        import joblib
        loaded = joblib.load(p)
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {
        k: loaded.get(k)
        for k in ("sample_rate", "n_channels", "filter_enabled",
                  "feature_set", "dataset_name")
        if loaded.get(k) is not None
    }


def _infer_dataset_preset(args, bundle_meta: dict) -> str | None:
    """Resolve which preset (if any) to apply, in priority order:
    1. Explicit --dataset flag.
    2. Bundle's dataset_name starts with 'tcc' → 'tcc'.
    3. Bundle's n_channels (8 → ninapro, 4 → tcc).
    4. --mode == 'ninapro' → 'ninapro'; --mode == 'hardware' → 'tcc'.
    Returns None if no preset can be resolved (legacy CLI path).
    """
    if args.dataset:
        return args.dataset
    ds_name = bundle_meta.get("dataset_name") or ""
    if ds_name.startswith("tcc"):
        return "tcc"
    if ds_name == "ninapro":
        return "ninapro"
    n_ch = bundle_meta.get("n_channels")
    if n_ch == 8:
        return "ninapro"
    if n_ch == 4:
        return "tcc"
    if args.mode == "ninapro":
        return "ninapro"
    if args.mode == "hardware":
        return "tcc"
    return None


def _warn_bundle_mismatch(preset_name: str, preset: dict, bundle_meta: dict) -> None:
    """Warn loudly if the bundle's metadata contradicts the active preset."""
    if not bundle_meta:
        return
    for key in ("n_channels", "sample_rate", "filter_enabled", "feature_set"):
        expected = preset.get(key)
        actual = bundle_meta.get(key)
        if actual is not None and expected is not None and actual != expected:
            print(
                f"WARNING: model bundle {key}={actual!r} does not match "
                f"--dataset {preset_name!r} preset {key}={expected!r}. "
                f"The pipeline may misbehave."
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="EMG Gesture Simulator — Gemeo Digital",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", choices=["keyboard", "synthetic", "ninapro", "demo", "hardware"],
        default="synthetic",
        help=(
            "Input mode (default: synthetic). "
            "hardware = USB-serial stream from the ESP32-S3 PCB (4 ch CSV @ 1 kHz). "
            "demo = hold key to show gesture, release to rest"
        ),
    )
    parser.add_argument(
        "--port", type=str, default="",
        help=(
            "Serial port for --mode hardware (e.g. /dev/tty.usbserial-XXXX on "
            "macOS, /dev/ttyUSB0 on Linux, COM3 on Windows). "
            "If omitted, the simulator tries to autodetect an ESP32 device."
        ),
    )
    parser.add_argument(
        "--baud", type=int, default=115200,
        help="Baud rate for --mode hardware (default: 115200, ignored over USB-CDC)",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without GUI (pipeline speed test)",
    )
    parser.add_argument(
        "--generate-emg", action="store_true",
        help="In keyboard mode, generate synthetic EMG through full pipeline",
    )
    parser.add_argument(
        "--data-path", type=str, default="",
        help="Path to NinaPro DB5 subject directory (for ninapro mode)",
    )
    parser.add_argument(
        "--model", type=str, default="",
        help="Path to trained model (.joblib) — SVM, LDA, or RF",
    )
    parser.add_argument(
        "--dataset", choices=list(DATASET_PRESETS.keys()), default=None,
        help=(
            "Acquisition source preset that pins n_channels, sample_rate, "
            "filter_enabled, and feature_set. 'ninapro' = 8ch/200Hz/digital-filter; "
            "'tcc' = 4ch/1kHz/no-digital-filter (HW analog already filters). "
            "If omitted, inferred from --model bundle or --mode."
        ),
    )
    parser.add_argument(
        "--features", choices=["td4", "td9"], default="td4",
        help="Feature set (default: td4)",
    )
    parser.add_argument(
        "--classifier", choices=["svm", "lda", "rf"], default="svm",
        help="Classifier type label for display (default: svm)",
    )
    parser.add_argument(
        "--n-channels", type=int, default=None,
        help="Number of EMG channels (default: 8 for ninapro, 4 otherwise)",
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Disable digital bandpass filter (when hardware already filters)",
    )
    parser.add_argument(
        "--gesture-threshold", type=float, default=None,
        help=(
            "Min confidence to switch the hand to an active gesture (default: "
            "config.gesture_confidence_threshold = 0.85). Higher = more strict."
        ),
    )
    parser.add_argument(
        "--rest-threshold", type=float, default=None,
        help=(
            "Min confidence to switch the hand to REST (default: "
            "config.rest_confidence_threshold = 0.40). Lower than the gesture "
            "threshold by design — REST is the safe default state."
        ),
    )
    parser.add_argument(
        "--rest-fallback-ms", type=float, default=None,
        help=(
            "If no class clears its threshold for this many ms, the hand drifts "
            "back to REST (default: config.rest_fallback_ms = 800). Set to 0 to "
            "disable the temporal fallback."
        ),
    )
    parser.add_argument(
        "--emg-y-range", type=float, default=None,
        help=(
            "Fixed EMG plot amplitude (±units shown per channel). Default: 800 "
            "for TCC hardware, 150 for NinaPro int8. Increase to zoom out if "
            "the trace clips; decrease to see small variations during rest."
        ),
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Window width (default: 1280)",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Window height (default: 720)",
    )
    parser.add_argument(
        "--fps", type=int, default=60,
        help="Target FPS (default: 60)",
    )
    return parser.parse_args()


def create_input_source(args, config: SimConfig):
    """Create the appropriate input source based on mode."""
    if args.mode in ("keyboard", "demo"):
        from simulator.input.keyboard import KeyboardSource
        return KeyboardSource(
            sample_rate=config.sample_rate,
            generate_emg=args.generate_emg if args.mode == "keyboard" else False,
        )
    elif args.mode == "synthetic":
        from simulator.input.synthetic import SyntheticSource
        return SyntheticSource(
            sample_rate=config.sample_rate,
            hold_range=config.gesture_hold_sec,
        )
    elif args.mode == "ninapro":
        if not args.data_path:
            print("Error: --data-path required for ninapro mode")
            sys.exit(1)
        from simulator.input.ninapro import NinaProSource
        return NinaProSource(
            data_path=args.data_path,
            target_rate=config.sample_rate,
            source_rate=config.ninapro_sample_rate,
            n_channels=config.n_channels,
        )
    elif args.mode == "hardware":
        from simulator.input.hardware import HardwareSource, autodetect_port
        port = args.port or autodetect_port() or ""
        if not port:
            print(
                "Error: no serial port found.\n"
                "  Pass --port /dev/tty.usbserial-XXXX (macOS), /dev/ttyUSB0 "
                "(Linux), or COM3 (Windows).",
            )
            sys.exit(1)
        if not args.port:
            print(f"Auto-detected serial port: {port}")
        return HardwareSource(
            port=port, baud=args.baud,
            n_channels=config.n_channels,
            sample_rate=config.sample_rate,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


def main():
    args = parse_args()

    bundle_meta = _peek_bundle_metadata(args.model)
    preset_name = _infer_dataset_preset(args, bundle_meta)

    if preset_name is not None:
        preset = DATASET_PRESETS[preset_name]
        n_channels = args.n_channels if args.n_channels is not None else preset["n_channels"]
        sample_rate = preset["sample_rate"]
        filter_enabled = preset["filter_enabled"] and not args.no_filter
        feature_set = preset["feature_set"] if args.features == "td4" else args.features
        _warn_bundle_mismatch(preset_name, preset, bundle_meta)
    else:
        # Legacy path: keep existing behavior for users that don't pass --dataset.
        n_channels = args.n_channels if args.n_channels is not None else (
            8 if args.mode == "ninapro" else 4
        )
        sample_rate = 200 if args.mode == "ninapro" else 1000
        filter_enabled = not args.no_filter
        feature_set = args.features

    config = SimConfig(
        sample_rate=sample_rate,
        window_width=args.width,
        window_height=args.height,
        target_fps=args.fps,
        model_path=args.model,
        feature_set=feature_set,
        classifier_type=args.classifier,
        n_channels=n_channels,
        filter_enabled=filter_enabled,
    )
    # CLI overrides for the gesture-switching policy.
    if args.gesture_threshold is not None:
        config.gesture_confidence_threshold = args.gesture_threshold
    if args.rest_threshold is not None:
        config.rest_confidence_threshold = args.rest_threshold
    if args.rest_fallback_ms is not None:
        config.rest_fallback_ms = args.rest_fallback_ms
    # Default EMG plot range depends on the dataset: NinaPro is int8 (±128
    # nominal) while the ESP32 hardware delivers post-DC-removal values up
    # to roughly ±1000–1500 during strong contractions.
    if args.emg_y_range is not None:
        config.emg_plot_y_range = args.emg_y_range
    elif preset_name == "ninapro":
        config.emg_plot_y_range = 150.0

    input_source = create_input_source(args, config)

    app = SimulatorApp(
        config=config,
        input_source=input_source,
        mode=args.mode,
        headless=args.headless,
    )

    nyquist = sample_rate / 2 - 1
    filter_status = (
        f"ON (20-{min(config.bandpass_high, nyquist):.0f} Hz)" if filter_enabled
        else "OFF (analog or disabled)"
    )

    print(f"Starting EMG Gesture Simulator")
    print(f"  Mode: {args.mode}")
    print(f"  Dataset preset: {preset_name or '(legacy)'}")
    print(f"  Features: {feature_set.upper()}")
    print(f"  Channels: {n_channels}")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Filter: {filter_status}")
    print(f"  Classifier: {args.classifier.upper() if config.model_path else 'Dummy (RMS)'}")
    if bundle_meta:
        print(f"  Bundle metadata: {bundle_meta}")
    print(f"  Window: {config.window_width}x{config.window_height}")
    print(
        f"  Switch policy: gesture≥{config.gesture_confidence_threshold:.2f}, "
        f"REST≥{config.rest_confidence_threshold:.2f}, "
        f"fallback→REST after {config.rest_fallback_ms:.0f} ms",
    )
    print()

    app.run()


if __name__ == "__main__":
    main()
