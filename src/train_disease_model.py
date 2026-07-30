"""
Train all four Crop Disease Detection models (CNN, MobileNetV2,
EfficientNetB0, ResNet50) on the PlantVillage-style dataset placed at
datasets/disease_dataset/<class_name>/*.jpg

Usage (from the project root):
    python -m src.train_disease_model                # trains all 4 models
    python -m src.train_disease_model --model CNN     # trains only one
"""

import os
import json
import argparse
import tensorflow as tf

from src import config
from src.data_preprocessing import get_datasets
from src.model_builders import build_model


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def train_one_model(model_key, train_ds, val_ds, num_classes):
    print(f"\n{'='*60}\nTraining {model_key}\n{'='*60}")
    model, backbone = build_model(model_key, num_classes)
    compile_model(model, config.LEARNING_RATE)

    ckpt_path = os.path.join(config.MODELS_DIR, config.MODEL_REGISTRY[model_key]["filename"])
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, save_best_only=True, monitor="val_accuracy", mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2
        ),
    ]

    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS_HEAD,
        callbacks=callbacks,
    )

    history_fine = None
    if backbone is not None:
        # Fine-tune: unfreeze the top portion of the backbone at a low LR
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        compile_model(model, config.FINE_TUNE_LR)

        history_fine = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.EPOCHS_FINE_TUNE,
            callbacks=callbacks,
        )

    model.save(ckpt_path)
    print(f"Saved best {model_key} model to {ckpt_path}")

    # persist history for the Dashboard's accuracy/loss curves
    hist_path = os.path.join(config.LOGS_DIR, f"{model_key}_history.json")
    combined = {"head": history_head.history}
    if history_fine is not None:
        combined["fine_tune"] = history_fine.history
    with open(hist_path, "w") as f:
        json.dump(combined, f)

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(config.MODEL_REGISTRY.keys()) + ["all"],
        default="all",
        help="Which model to train. Default trains all four.",
    )
    args = parser.parse_args()

    train_ds, val_ds, test_ds, class_names = get_datasets()
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    targets = list(config.MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    for model_key in targets:
        train_one_model(model_key, train_ds, val_ds, num_classes)

    print("\nAll requested models trained. Run src/evaluate.py next to score them on the test split.")


if __name__ == "__main__":
    main()
