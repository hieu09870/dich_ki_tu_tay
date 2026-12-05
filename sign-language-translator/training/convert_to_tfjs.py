"""
convert_to_tfjs.py - Convert trained model to TensorFlow.js format

Usage:
    python convert_to_tfjs.py [--model-path saved_model] [--output-dir ../model]

This script:
  1. Loads the trained Keras model (SavedModel or .h5)
  2. Converts it to TensorFlow.js LayersModel format
  3. Copies label mapping and scaler parameters to the output directory
  4. Prints instructions for loading in the web app

Requirements:
    pip install tensorflowjs
"""

import argparse
import json
import os
import shutil
import sys

# Suppress oneDNN and TensorFlow verbose info messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert trained ASL model to TensorFlow.js format"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="saved_model",
        help="Path to the saved model directory (default: saved_model)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../model",
        help="Output directory for TF.js files (default: ../model)",
    )
    return parser.parse_args()


def find_model(model_path):
    """Locate the Keras model — accepts a SavedModel dir, .h5 file, or parent dir."""
    # Direct .h5 file
    if model_path.endswith(".h5") and os.path.isfile(model_path):
        return model_path, "h5"

    # SavedModel directory (contains saved_model.pb)
    if os.path.isdir(model_path):
        if os.path.isfile(os.path.join(model_path, "saved_model.pb")):
            return model_path, "saved_model"
        # Maybe the path is the parent that contains saved_model/
        sub = os.path.join(model_path, "saved_model")
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "saved_model.pb")):
            return sub, "saved_model"
        # Try .h5 inside directory
        for fname in os.listdir(model_path):
            if fname.endswith(".h5"):
                return os.path.join(model_path, fname), "h5"

    print(f"[ERROR] Cannot find a valid model at: {model_path}")
    print("        Provide a SavedModel directory or an .h5 file.")
    sys.exit(1)


def convert_model(model_source, model_type, output_dir):
    """Load the model and convert to TF.js LayersModel format."""
    print(f"[INFO] Loading model from: {model_source}  (format: {model_type})")
    model = tf.keras.models.load_model(model_source)
    model.summary()

    os.makedirs(output_dir, exist_ok=True)

    # Use tensorflowjs converter
    try:
        import tensorflowjs as tfjs

        print(f"\n[INFO] Converting to TensorFlow.js LayersModel…")
        tfjs.converters.save_keras_model(model, output_dir)
        print(f"[INFO] TF.js model saved to {output_dir}/")
    except ImportError:
        print("[ERROR] tensorflowjs package not found.")
        print("        Install it:  pip install tensorflowjs")
        sys.exit(1)


def copy_metadata(model_path, output_dir):
    """Copy label_mapping.json and scaler_params.json next to the TF.js model."""
    # Determine the directory that holds metadata files
    if os.path.isfile(model_path):
        meta_dir = os.path.dirname(model_path)
    else:
        meta_dir = model_path
        # If model_path was …/saved_model/saved_model, go up one level
        parent = os.path.dirname(model_path)
        if not os.path.isfile(os.path.join(meta_dir, "label_mapping.json")):
            meta_dir = parent

    files_to_copy = ["label_mapping.json", "scaler_params.json"]
    for fname in files_to_copy:
        src = os.path.join(meta_dir, fname)
        if os.path.isfile(src):
            dst = os.path.join(output_dir, fname)
            shutil.copy2(src, dst)
            print(f"[INFO] Copied {fname} → {dst}")
        else:
            print(f"[WARN] {fname} not found in {meta_dir} — skipping.")


def print_instructions(output_dir):
    """Print usage instructions for the web app."""
    abs_dir = os.path.abspath(output_dir)
    print("\n" + "═" * 60)
    print("  Conversion Complete!")
    print("═" * 60)
    print(f"\n  Output directory: {abs_dir}")
    print("\n  Files created:")

    for f in sorted(os.listdir(abs_dir)):
        size_kb = os.path.getsize(os.path.join(abs_dir, f)) / 1024
        print(f"    • {f}  ({size_kb:.1f} KB)")

    print(
        """
  ┌─────────────────────────────────────────────────────┐
  │  Loading the model in your web app (JavaScript):    │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  // 1. Load TF.js model                             │
  │  const model = await tf.loadLayersModel(            │
  │      'model/model.json'                             │
  │  );                                                 │
  │                                                     │
  │  // 2. Load label mapping                           │
  │  const res = await fetch('model/label_mapping.json')│
  │  const labelMap = await res.json();                 │
  │                                                     │
  │  // 3. Load scaler params                           │
  │  const sr = await fetch('model/scaler_params.json') │
  │  const scaler = await sr.json();                    │
  │                                                     │
  │  // 4. Preprocess landmarks                         │
  │  function preprocess(landmarks) {                   │
  │    const flat = landmarks.flatMap(                  │
  │      lm => [lm.x, lm.y, lm.z]                     │
  │    );                                               │
  │    const scaled = flat.map((v, i) =>                │
  │      (v - scaler.mean[i]) / scaler.scale[i]        │
  │    );                                               │
  │    return tf.tensor2d([scaled]);                    │
  │  }                                                  │
  │                                                     │
  │  // 5. Predict                                      │
  │  const input = preprocess(handLandmarks);           │
  │  const pred  = model.predict(input);                │
  │  const idx   = pred.argMax(1).dataSync()[0];        │
  │  const letter = labelMap[idx];                      │
  │                                                     │
  └─────────────────────────────────────────────────────┘
"""
    )


def main():
    args = parse_args()

    print("═" * 60)
    print("  ASL Model → TensorFlow.js Converter")
    print("═" * 60)

    model_source, model_type = find_model(args.model_path)
    convert_model(model_source, model_type, args.output_dir)
    copy_metadata(args.model_path, args.output_dir)
    print_instructions(args.output_dir)


if __name__ == "__main__":
    main()
