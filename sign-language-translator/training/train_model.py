"""
train_model.py - Train the Spatio-Temporal sign classifier (v2)

Usage:
    python train_model.py [--epochs 150] [--aug 15] [--batch-size 64]

Pipeline:
    dataset_seq.npz (raw sequences)
      -> split train / validation BY ORIGINAL SAMPLE (no augmentation leakage)
      -> augment training sequences on the fly (time-warp, mirror, rotation, jitter...)
      -> sign_features.extract_features  (279-dim vector, identical to js/signModel.js)
      -> StandardScaler -> MLP -> export ../model/trained_mlp.json (SignAI-SeqMLP-v2)
"""

import argparse
import json
import os
import sys

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras
from tensorflow.keras import layers, callbacks

from sign_features import (
    NUM_FEATURES,
    SEQ_LEN,
    WINDOW_MS,
    augment_sequence,
    extract_features,
    label_type,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "dataset_seq.npz")
WEB_MODEL_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "model", "trained_mlp.json"))


def parse_args():
    p = argparse.ArgumentParser(description="Train SignAI spatio-temporal classifier")
    p.add_argument("--data", default=DATA_PATH)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--aug", type=int, default=15, help="Augmented copies per training sample")
    p.add_argument("--output-dir", default=os.path.join(SCRIPT_DIR, "saved_model"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_sequences(path):
    if not os.path.isfile(path):
        print(f"[ERROR] Khong tim thay {path}")
        print("        Hay chay 'python collect_data.py' truoc (du lieu cu dataset.csv se tu dong chuyen doi).")
        sys.exit(1)
    data = np.load(path, allow_pickle=False)
    X = data["X"].astype(np.float64)
    y = data["y"].astype(str)
    if X.shape[1] != SEQ_LEN:
        print(f"[ERROR] Dataset seq_len={X.shape[1]} khac SEQ_LEN={SEQ_LEN}.")
        sys.exit(1)
    return X, y


def featurize(seqs):
    return np.stack([extract_features(s) for s in seqs]).astype(np.float32)


def build_model(num_classes, num_features):
    reg = keras.regularizers.l2(1e-4)
    return keras.Sequential(
        [
            layers.Input(shape=(num_features,), name="features"),
            layers.Dense(256, activation="relu", kernel_regularizer=reg, name="dense_1"),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.35, name="dropout_1"),
            layers.Dense(128, activation="relu", kernel_regularizer=reg, name="dense_2"),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.3, name="dropout_2"),
            layers.Dense(64, activation="relu", kernel_regularizer=reg, name="dense_3"),
            layers.Dropout(0.2, name="dropout_3"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="signai_seq_classifier",
    )


def export_web_json(model, scaler, label_names, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exported = []
    for layer in model.layers:
        lt = layer.__class__.__name__
        if lt == "Dense":
            W, b = layer.get_weights()
            exported.append({
                "type": "Dense",
                "activation": layer.get_config().get("activation", "linear"),
                "W": np.round(W, 6).tolist(),
                "b": np.round(b, 6).tolist(),
            })
        elif lt == "BatchNormalization":
            gamma, beta, mean, var = layer.get_weights()
            scale = gamma / np.sqrt(var + layer.epsilon)
            exported.append({
                "type": "BatchNorm",
                "scale": np.round(scale, 6).tolist(),
                "offset": np.round(beta - mean * scale, 6).tolist(),
            })

    payload = {
        "format": "SignAI-SeqMLP-v2",
        "num_features": NUM_FEATURES,
        "seq_len": SEQ_LEN,
        "window_ms": WINDOW_MS,
        "mirror_x": True,
        "labels": label_names,
        "label_types": {l: label_type(l) for l in label_names},
        "scaler": {
            "mean": np.round(scaler.mean_, 6).tolist(),
            "scale": np.round(scaler.scale_, 6).tolist(),
        },
        "layers": exported,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[INFO] Exported web model -> {path}")


def save_plots(history, y_true, y_pred, labels):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(history.history["accuracy"], label="train")
    a1.plot(history.history["val_accuracy"], label="val")
    a1.set_title("Accuracy"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(history.history["loss"], label="train")
    a2.plot(history.history["val_loss"], label="val")
    a2.set_title("Loss"); a2.legend(); a2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "training_history.png"), dpi=130)
    plt.close()

    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.7), max(6, len(labels) * 0.6)))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "confusion_matrix.png"), dpi=130)
    plt.close()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    keras.utils.set_random_seed(args.seed)

    print("=" * 60)
    print("  SignAI Spatio-Temporal Training v2")
    print("=" * 60)

    X_seq, y_raw = load_sequences(args.data)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    labels = le.classes_.tolist()

    print(f"[INFO] {len(X_seq)} sequences, {len(labels)} classes")
    for i, l in enumerate(labels):
        n = int((y == i).sum())
        warn = "  <- it mau, nen >= 20" if n < 20 else ""
        print(f"  {l:<12s} [{label_type(l):<7s}] {n:>4d}{warn}")

    if len(labels) < 2:
        print("[ERROR] Can it nhat 2 nhan khac nhau de train.")
        sys.exit(1)

    # 1) Split by original sample
    counts = np.bincount(y)
    stratify = y if counts.min() >= 2 else None
    idx_tr, idx_va = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=args.seed, stratify=stratify
    )

    # 2) Augment training set (+ originals); validation = originals + 1 augmented view
    print(f"\n[INFO] Augmenting {len(idx_tr)} training sequences x{args.aug} ...")
    tr_seqs, tr_y = [], []
    for i in idx_tr:
        tr_seqs.append(X_seq[i]); tr_y.append(y[i])
        for _ in range(args.aug):
            tr_seqs.append(augment_sequence(X_seq[i], rng)); tr_y.append(y[i])

    va_seqs, va_y = [], []
    for i in idx_va:
        va_seqs.append(X_seq[i]); va_y.append(y[i])
        va_seqs.append(augment_sequence(X_seq[i], rng)); va_y.append(y[i])

    print("[INFO] Extracting features ...")
    X_tr = featurize(tr_seqs); y_tr = np.array(tr_y)
    X_va = featurize(va_seqs); y_va = np.array(va_y)
    X_va_orig = featurize([X_seq[i] for i in idx_va]); y_va_orig = y[idx_va]

    scaler = StandardScaler().fit(X_tr)
    scaler.scale_[scaler.scale_ < 1e-6] = 1.0
    X_tr_s, X_va_s, X_vo_s = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_va_orig)

    cw = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_tr)
    class_weight = {i: float(w) for i, w in enumerate(cw)}

    # 3) Train
    model = build_model(len(labels), NUM_FEATURES)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    history = model.fit(
        X_tr_s, y_tr,
        validation_data=(X_va_s, y_va),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[
            callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5, verbose=1),
        ],
        verbose=2,
    )

    # 4) Evaluate on untouched validation originals
    probs = model.predict(X_vo_s, verbose=0)
    y_pred = probs.argmax(1)
    acc = float((y_pred == y_va_orig).mean())
    print("\n" + "=" * 60)
    print(f"  Validation accuracy (original samples): {acc * 100:.1f}%")
    print("=" * 60)
    print(classification_report(y_va_orig, y_pred, labels=list(range(len(labels))),
                                target_names=labels, zero_division=0))

    cm = confusion_matrix(y_va_orig, y_pred, labels=range(len(labels)))
    confusions = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i, j] > 0:
                confusions.append((cm[i, j], labels[i], labels[j]))
    if confusions:
        print("[INFO] Cap hay bi nham nhat (that -> du doan):")
        for n, a, b in sorted(confusions, reverse=True)[:8]:
            print(f"    {a:>12s} -> {b:<12s} : {n}")
        print("  => Thu them mau cho cac nhan tren, lam cu chi ro rang khac biet hon.\n")

    save_plots(history, y_va_orig, y_pred, labels)

    os.makedirs(args.output_dir, exist_ok=True)
    model.save(os.path.join(args.output_dir, "signai_seq_model.keras"))
    export_web_json(model, scaler, labels, WEB_MODEL_PATH)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  - Val accuracy : {acc * 100:.1f}%")
    print(f"  - Labels       : {labels}")
    print(f"  - Web model    : {WEB_MODEL_PATH}")
    print("=" * 60)
    print("Mo http://localhost:8000 va nhan Ctrl+F5 de dung model moi.\n")


if __name__ == "__main__":
    main()
