"""Train a compact scratch CNN baseline on the committed AvianVision split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import tensorflow as tf

from data_pipeline import IMG_SIZE, NUM_CLASSES, load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models"
MODEL_ROOT.mkdir(exist_ok=True)

EPOCHS = 30


def conv_block(x: tf.Tensor, filters: int, dropout_rate: float, name: str) -> tf.Tensor:
    """A regularized convolutional block suitable for this small dataset."""
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_batch_norm")(x)
    x = tf.keras.layers.ReLU(name=f"{name}_relu")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"{name}_max_pool")(x)
    return tf.keras.layers.Dropout(dropout_rate, name=f"{name}_dropout")(x)


def build_model() -> tf.keras.Model:
    """Build a compact 3-block CNN with [0, 1] scaling embedded in-model."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="raw_rgb_input")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="cnn_preprocessing")(inputs)
    x = conv_block(x, filters=32, dropout_rate=0.10, name="block1")
    x = conv_block(x, filters=64, dropout_rate=0.15, name="block2")
    x = conv_block(x, filters=128, dropout_rate=0.25, name="block3")
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.40, name="classifier_dropout")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn_birds")


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    datasets = load_datasets()
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    start_time = time.perf_counter()
    model.fit(
        datasets.train,
        validation_data=datasets.validation,
        epochs=EPOCHS,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_ROOT / "custom_cnn_best.keras",
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.CSVLogger(MODEL_ROOT / "custom_cnn_history.csv"),
        ],
    )
    elapsed = time.perf_counter() - start_time
    model.save(MODEL_ROOT / "custom_cnn_final.keras")

    meta = {
        "architecture": "Custom CNN",
        "total_training_seconds": round(elapsed, 2),
    }
    (MODEL_ROOT / "custom_cnn_training_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("Custom CNN training completed:", meta)


if __name__ == "__main__":
    main()
