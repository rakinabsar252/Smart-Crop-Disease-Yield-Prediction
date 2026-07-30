"""
Data loading & preprocessing for the Crop Disease Detection module.

Expects an ImageFolder-style directory (this is exactly how the Kaggle
PlantVillage dataset is structured once you unzip it):

    datasets/disease_dataset/<class_name>/<image>.jpg

Provides:
    get_datasets()          -> train_ds, val_ds, test_ds, class_names
    get_class_names()       -> list[str]
"""

import os
import json
import tensorflow as tf

from src import config


def _list_class_names():
    if not os.path.isdir(config.DATASET_DIR):
        raise FileNotFoundError(
            f"Dataset folder not found at {config.DATASET_DIR}. "
            "Place your Kaggle PlantVillage folders (one sub-folder per class) there."
        )
    classes = sorted(
        d for d in os.listdir(config.DATASET_DIR)
        if os.path.isdir(os.path.join(config.DATASET_DIR, d))
    )
    if not classes:
        raise FileNotFoundError(
            f"No class sub-folders found inside {config.DATASET_DIR}."
        )
    return classes


def get_class_names():
    path = os.path.join(config.MODELS_DIR, "class_names.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return _list_class_names()


def _save_class_names(class_names):
    path = os.path.join(config.MODELS_DIR, "class_names.json")
    with open(path, "w") as f:
        json.dump(class_names, f, indent=2)


def get_datasets():
    """
    Builds train/val/test tf.data.Dataset objects directly from the folder
    structure, with an 80/15/15-ish split (test carved out of the raw
    validation split for a clean held-out evaluation set).
    """
    class_names = _list_class_names()

    raw_train = tf.keras.utils.image_dataset_from_directory(
        config.DATASET_DIR,
        validation_split=config.VAL_SPLIT + config.TEST_SPLIT,
        subset="training",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=class_names,
    )

    raw_holdout = tf.keras.utils.image_dataset_from_directory(
        config.DATASET_DIR,
        validation_split=config.VAL_SPLIT + config.TEST_SPLIT,
        subset="validation",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=class_names,
    )

    # split the holdout batches roughly in half -> validation / test
    holdout_batches = tf.data.experimental.cardinality(raw_holdout).numpy()
    val_batches = holdout_batches // 2

    val_ds = raw_holdout.take(val_batches)
    test_ds = raw_holdout.skip(val_batches)

    _save_class_names(class_names)

    # Augmentation applied only to the training stream
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
    ])

    normalization = tf.keras.layers.Rescaling(1. / 255)

    def prep_train(x, y):
        x = augmentation(x, training=True)
        x = normalization(x)
        return x, y

    def prep_eval(x, y):
        x = normalization(x)
        return x, y

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = raw_train.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    test_ds = test_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names
