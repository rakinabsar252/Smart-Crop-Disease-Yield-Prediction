"""
Quick diagnostic: try loading cnn_model.keras and print whether it works.
Run this from the project root with the venv activated:
    python test_load_model.py
"""

import os
import tensorflow as tf

print("TensorFlow version:", tf.__version__)

MODEL_PATH = os.path.join("models", "cnn_model.keras")

print(f"\nChecking file: {MODEL_PATH}")
print("Exists:", os.path.exists(MODEL_PATH))
if os.path.exists(MODEL_PATH):
    print("Size (bytes):", os.path.getsize(MODEL_PATH))

print("\nAttempting to load model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("SUCCESS: model loaded.")
    model.summary()
except Exception as e:
    print("FAILED to load model.")
    print("Error type:", type(e).__name__)
    print("Error message:", str(e))