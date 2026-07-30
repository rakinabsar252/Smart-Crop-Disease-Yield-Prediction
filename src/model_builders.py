"""
Model architectures for Crop Disease Detection.
Four options, matching the UI's radio selection:
    - CNN (built from scratch)
    - MobileNetV2 (transfer learning)
    - EfficientNetB0 (transfer learning)
    - ResNet50 (transfer learning)
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from src import config


def build_cnn(num_classes):
    """A compact CNN baseline trained from scratch."""
    inputs = layers.Input(shape=(*config.IMG_SIZE, 3))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name="CNN_Scratch")
    return model, None  # no backbone to fine-tune later


def _build_transfer_model(backbone_name, num_classes):
    input_shape = (*config.IMG_SIZE, 3)

    if backbone_name == "MobileNetV2":
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    elif backbone_name == "EfficientNetB0":
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    elif backbone_name == "ResNet50":
        backbone = tf.keras.applications.ResNet50(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    backbone.trainable = False  # frozen for the head-training phase

    inputs = layers.Input(shape=input_shape)
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name=backbone_name)
    return model, backbone


def build_model(model_key, num_classes):
    """
    model_key: one of the keys in config.MODEL_REGISTRY
    Returns (model, backbone_or_None)
    """
    if model_key == "CNN":
        return build_cnn(num_classes)
    backbone_name = config.MODEL_REGISTRY[model_key]["backbone"]
    return _build_transfer_model(backbone_name, num_classes)
