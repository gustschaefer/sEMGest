"""Train a dummy classifier on synthetic EMG features for demo purposes.

Supports SVM-RBF, LDA, and Random Forest with TD4 or TD9 feature sets.

Usage:
    python simulator/tools/train_dummy_model.py --output simulator/models/svm_model.joblib
    python simulator/tools/train_dummy_model.py --classifier lda --features td4 -o simulator/models/lda_model.joblib
    python simulator/tools/train_dummy_model.py --classifier rf --features td9 -o simulator/models/rf_model.joblib
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import joblib

from simulator.core.features import create_extractor
from simulator.data.emg_profiles import ACTIVATION_PROFILES, NUM_CHANNELS
from simulator.data.gestures import NUM_GESTURES, GESTURE_NAMES, Gesture, NINAPRO_DB5_MAPPING


def generate_training_data(n_per_gesture: int = 200, window_size: int = 256,
                           sample_rate: int = 1000, seed: int = 42,
                           feature_set: str = "td4"):
    """Generate synthetic EMG features for all gestures."""
    rng = np.random.default_rng(seed)
    extractor = create_extractor(feature_set)

    X = []
    y = []

    for gesture_id in range(NUM_GESTURES):
        activation = ACTIVATION_PROFILES[gesture_id]

        for _ in range(n_per_gesture):
            window = np.zeros((NUM_CHANNELS, window_size))
            for ch in range(NUM_CHANNELS):
                amp = activation[ch]
                # Add variation
                amp_var = amp * rng.uniform(0.7, 1.3)
                noise = rng.normal(0, amp_var * 0.3, window_size)
                t = np.arange(window_size) / sample_rate
                for _ in range(int(amp * 12)):
                    freq = rng.uniform(20, 200)
                    burst_amp = rng.uniform(0.1, 0.5) * amp_var
                    phase = rng.uniform(0, 2 * np.pi)
                    noise += burst_amp * np.sin(2 * np.pi * freq * t + phase)
                window[ch] = noise

            features = extractor.extract(window)
            X.append(features)
            y.append(gesture_id)

    return np.array(X), np.array(y)


def build_classifier(classifier_type: str, svm_c: float = 25.0,
                     svm_gamma: float = 0.5):
    """Create a classifier instance by name."""
    if classifier_type == "svm":
        return SVC(C=svm_c, gamma=svm_gamma, kernel="rbf",
                   probability=True, random_state=42)
    elif classifier_type == "lda":
        return LinearDiscriminantAnalysis()
    elif classifier_type == "rf":
        return RandomForestClassifier(n_estimators=30, bootstrap=True,
                                      random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Unknown classifier: {classifier_type!r}. "
                         "Use 'svm', 'lda', or 'rf'.")


def main():
    parser = argparse.ArgumentParser(
        description="Train dummy classifier on synthetic EMG"
    )
    parser.add_argument("--output", "-o", type=str,
                        default="simulator/models/svm_model.joblib",
                        help="Output path for trained model bundle")
    parser.add_argument("--n-samples", type=int, default=200,
                        help="Samples per gesture for training")
    parser.add_argument("--features", type=str, default="td4",
                        choices=["td4", "td9"],
                        help="Feature set: td4 or td9")
    parser.add_argument("--classifier", type=str, default="svm",
                        choices=["svm", "lda", "rf"],
                        help="Classifier: svm, lda, or rf")
    parser.add_argument("--c", type=float, default=25.0,
                        help="SVM C parameter (only for svm)")
    parser.add_argument("--gamma", type=float, default=0.5,
                        help="SVM gamma parameter (only for svm)")
    args = parser.parse_args()

    clf_names = {"svm": "SVM-RBF", "lda": "LDA", "rf": "Random Forest"}
    clf_label = clf_names[args.classifier]

    print(f"Generating training data ({args.n_samples} samples x "
          f"{NUM_GESTURES} gestures, features={args.features})...")
    X, y = generate_training_data(
        n_per_gesture=args.n_samples,
        feature_set=args.features,
    )
    print(f"  Feature matrix: {X.shape}")
    print(f"  Labels: {np.bincount(y)}")

    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"\nTraining {clf_label} ...")
    model = build_classifier(args.classifier, svm_c=args.c,
                             svm_gamma=args.gamma)

    # Cross-validation
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy")
    print(f"  5-fold CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

    # Train on full data
    model.fit(X_scaled, y)
    train_acc = model.score(X_scaled, y)
    print(f"  Training accuracy: {train_acc:.3f}")

    # Save as bundled dict with metadata
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_set": args.features,
        "n_channels": NUM_CHANNELS,
        "gesture_map": {int(k): v for k, v in NINAPRO_DB5_MAPPING.items()},
        "n_gestures": NUM_GESTURES,
        "gesture_names": {int(k): v for k, v in GESTURE_NAMES.items()},
        "classifier_type": args.classifier,
    }
    joblib.dump(bundle, output_path)
    print(f"\nModel bundle saved to {output_path}")

    # Quick test
    print("\nQuick prediction test:")
    for g in Gesture:
        idx = np.where(y == g.value)[0][:5]
        preds = model.predict(X_scaled[idx])
        name = GESTURE_NAMES[g]
        print(f"  {name:>20s}: predicted {preds}")


if __name__ == "__main__":
    main()
