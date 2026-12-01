"""Train MobileNetV2 on the committed AvianVision data manifests."""

from __future__ import annotations

import json
import time
from pathlib import Path

import tensorflow as tf

from data_pipeline import IMG_SIZE, NUM_CLASSES, load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models"
MODEL_ROOT.mkdir(exist_ok=True)

FROZEN_EPOCHS = 20
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LAYERS = 30


def build_model() -> tf.keras.Model:
    """Build MobileNetV2 with its [-1, 1] preprocessing inside the model."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="raw_rgb_input")
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocessing"
    )(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.30, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_birds")


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def callbacks(stage: str) -> list[tf.keras.callbacks.Callback]:
    """Use validation-only decisions; the official test set remains untouched."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_ROOT / f"mobilenetv2_{stage}_best.keras",
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(MODEL_ROOT / f"mobilenetv2_{stage}_history.csv"),
    ]


def _find_backbone(model: tf.keras.Model) -> tf.keras.Model:
    """Locate the nested MobileNetV2 backbone regardless of serialized layer name."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            return layer
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("MobileNetV2 backbone not found in model.")


def enable_top_layer_fine_tuning(model: tf.keras.Model) -> None:
    """Unfreeze only the final MobileNetV2 layers and keep BatchNorm fixed."""
    backbone = _find_backbone(model)
    backbone.trainable = True
    for layer in backbone.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in backbone.layers[-FINE_TUNE_LAYERS:]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    datasets = load_datasets()

    model = build_model()
    compile_model(model, learning_rate=1e-3)
    model.summary()

    frozen_start = time.perf_counter()
    model.fit(
        datasets.train,
        validation_data=datasets.validation,
        epochs=FROZEN_EPOCHS,
        callbacks=callbacks("frozen"),
    )
    frozen_seconds = time.perf_counter() - frozen_start
    model.save(MODEL_ROOT / "mobilenetv2_frozen_final.keras")

    model = tf.keras.models.load_model(MODEL_ROOT / "mobilenetv2_frozen_best.keras")
    enable_top_layer_fine_tuning(model)
    compile_model(model, learning_rate=1e-5)

    finetune_start = time.perf_counter()
    model.fit(
        datasets.train,
        validation_data=datasets.validation,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks("finetuned"),
    )
    finetune_seconds = time.perf_counter() - finetune_start
    model.save(MODEL_ROOT / "mobilenetv2_finetuned_final.keras")

    meta = {
        "architecture": "MobileNetV2",
        "frozen_training_seconds": round(frozen_seconds, 2),
        "finetune_training_seconds": round(finetune_seconds, 2),
        "total_training_seconds": round(frozen_seconds + finetune_seconds, 2),
    }
    (MODEL_ROOT / "mobilenetv2_training_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("MobileNetV2 training completed:", meta)


if __name__ == "__main__":
    main()
