def build_model(architecture, input_shape, dropout=0.2):
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except Exception as exc:
        raise ImportError(
            "TensorFlow/Keras is required for temporal model training. "
            "Install TensorFlow 2.21.0 or repair the current environment."
        ) from exc

    inputs = keras.Input(shape=input_shape)
    if architecture == "cnn":
        x = layers.Conv1D(32, 3, padding="causal", activation="relu")(inputs)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(32, activation="relu")(x)
    elif architecture == "lstm":
        x = layers.LSTM(32)(inputs)
    elif architecture == "bilstm":
        x = layers.Bidirectional(layers.LSTM(32))(inputs)
    elif architecture == "cnn_transformer":
        x = layers.Conv1D(32, 3, padding="causal", activation="relu")(inputs)
        attention = layers.MultiHeadAttention(num_heads=2, key_dim=16)
        x = attention(x, x)
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model
