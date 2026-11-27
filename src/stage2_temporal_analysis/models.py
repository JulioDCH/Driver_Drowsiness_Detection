"""Small sequence classifiers for 30-frame facial-feature windows."""

import keras
from keras import layers

ARCHITECTURES = ("cnn", "lstm", "bilstm", "cnn_transformer")


@keras.saving.register_keras_serializable(package="stage2")
class PositionalEmbedding(layers.Layer):
    """Adds a learned embedding of each time step (attention is order-blind)."""

    def build(self, input_shape):
        self.positions = self.add_weight(
            shape=(input_shape[1], input_shape[2]), initializer="uniform", name="positions"
        )

    def call(self, inputs):
        return inputs + self.positions


def build_model(architecture, input_shape, dropout=0.2, learning_rate=1e-3, n_classes=2):
    """Binary (sigmoid) for n_classes == 2, softmax over n_classes otherwise."""
    inputs = keras.Input(shape=input_shape)
    if architecture == "cnn":
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(inputs)
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
    elif architecture == "lstm":
        x = layers.LSTM(32)(inputs)
    elif architecture == "bilstm":
        x = layers.Bidirectional(layers.LSTM(32))(inputs)
    elif architecture == "cnn_transformer":
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(inputs)
        x = PositionalEmbedding()(x)
        attention = layers.MultiHeadAttention(num_heads=2, key_dim=16, dropout=dropout)(x, x)
        x = layers.LayerNormalization()(x + attention)
        feed_forward = layers.Dense(64, activation="relu")(x)
        x = layers.LayerNormalization()(x + layers.Dense(32)(feed_forward))
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    x = layers.Dropout(dropout)(x)
    x = layers.Dense(16, activation="relu")(x)
    if n_classes > 2:
        outputs = layers.Dense(n_classes, activation="softmax")(x)
        model = keras.Model(inputs, outputs, name=architecture)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        return model
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name=architecture)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model
