"""Transfer-learning classifiers: augmentation + normalization + backbone + head."""

import keras
from keras import layers

BACKBONES = {
    "MobileNetV2": keras.applications.MobileNetV2,
    "ResNet50V2": keras.applications.ResNet50V2,
}


def build_augmentation(config, seed):
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(
                config["rotation_degrees"] / 360, fill_mode="nearest", seed=seed + 1
            ),
            layers.RandomBrightness(config["brightness"], value_range=(0, 255), seed=seed + 2),
            layers.RandomContrast(config["contrast"], value_range=(0, 255), seed=seed + 3),
        ],
        name="augmentation",
    )


def build_model(config, num_classes, weights="imagenet"):
    """Return (model, backbone); the backbone starts frozen."""
    size = config["image_size"]
    model_config = config["model"]
    backbone = BACKBONES[model_config["backbone"]](
        include_top=False, weights=weights, input_shape=(size, size, 3)
    )
    backbone.trainable = False

    inputs = keras.Input((size, size, 3), name="image")
    x = build_augmentation(config["augmentation"], config["seed"])(inputs)
    # Both V2 backbones expect inputs in [-1, 1].
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="normalize")(x)
    # training=False keeps BatchNorm statistics fixed, also while fine-tuning.
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(model_config["dropout"], seed=config["seed"] + 4)(x)
    x = layers.Dense(model_config["dense_units"], activation="relu")(x)
    x = layers.Dropout(model_config["dropout"], seed=config["seed"] + 5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs), backbone


def unfreeze_top(backbone, fraction):
    """Make the last `fraction` of backbone layers trainable, except BatchNorm."""
    backbone.trainable = True
    cutoff = int(round(len(backbone.layers) * (1 - fraction)))
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(layer, layers.BatchNormalization)
