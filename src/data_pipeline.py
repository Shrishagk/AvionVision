"""Shared data contract for all AvianVision classification models.

Images deliberately leave this module in the 0--255 range.  Each model owns
its required normalization as part of its architecture, which keeps evaluation
fair: every model receives the same batches from the same CSV manifests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT / "dataset" / "CUB_200_2011" / "images"
PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"

IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 20
SHUFFLE_SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


@dataclass(frozen=True)
class DatasetBundle:
    """Datasets and the single label mapping derived from train.csv."""

    train: tf.data.Dataset
    validation: tf.data.Dataset
    test: tf.data.Dataset
    class_to_index: Dict[int, int]
    index_to_class: Dict[int, str]


def load_split_frames() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the committed split manifests without regenerating any split."""
    train = pd.read_csv(PROCESSED_ROOT / "train.csv")
    validation = pd.read_csv(PROCESSED_ROOT / "val.csv")
    test = pd.read_csv(PROCESSED_ROOT / "test.csv")
    return train, validation, test


def build_class_mappings(train_frame: pd.DataFrame) -> Tuple[Dict[int, int], Dict[int, str]]:
    """Create the established zero-based mapping from sorted original CUB IDs."""
    class_ids = sorted(train_frame["class_id"].unique())
    class_to_index = {int(class_id): index for index, class_id in enumerate(class_ids)}

    names_by_id = (
        train_frame[["class_id", "class_name"]]
        .drop_duplicates(subset="class_id")
        .set_index("class_id")["class_name"]
        .to_dict()
    )
    index_to_class = {
        index: str(names_by_id[class_id]) for class_id, index in class_to_index.items()
    }
    return class_to_index, index_to_class


def validate_split_contract(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    class_to_index: Dict[int, int],
) -> None:
    """Fail early if a manifest no longer matches the agreed project split."""
    expected_sizes = (480, 120, 600)
    actual_sizes = (len(train_frame), len(validation_frame), len(test_frame))
    if actual_sizes != expected_sizes:
        raise ValueError(
            f"Expected train/val/test sizes {expected_sizes}; found {actual_sizes}. "
            "Do not regenerate or alter the committed manifests."
        )
    if len(class_to_index) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes; found {len(class_to_index)}.")

    expected_ids = set(class_to_index)
    for split_name, frame, per_class in (
        ("train", train_frame, 24),
        ("validation", validation_frame, 6),
        ("test", test_frame, 30),
    ):
        counts = frame.groupby("class_id").size()
        if set(counts.index) != expected_ids or not (counts == per_class).all():
            raise ValueError(
                f"{split_name}.csv no longer has the expected {per_class} images per class."
            )

    split_ids = [set(frame["image_id"]) for frame in (train_frame, validation_frame, test_frame)]
    if split_ids[0] & split_ids[1] or split_ids[0] & split_ids[2] or split_ids[1] & split_ids[2]:
        raise ValueError("Split manifests contain overlapping image IDs.")


def build_augmentation() -> tf.keras.Sequential:
    """Return the augmentation sequence used by the EfficientNetB0 training code."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="training_augmentation",
    )


def load_image(
    image_path: tf.Tensor,
    label: tf.Tensor,
    training: bool,
    augmentation: tf.keras.Sequential,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Decode RGB JPEGs and return 224x224 float images in the 0--255 range."""
    image = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    if training:
        image = augmentation(image, training=True)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, label


def create_dataset(
    frame: pd.DataFrame,
    class_to_index: Dict[int, int],
    *,
    training: bool = False,
) -> tf.data.Dataset:
    """Build a batched dataset using an existing manifest, never a random split."""
    paths = [str(IMAGE_ROOT / path) for path in frame["image_path"]]
    labels = [class_to_index[int(class_id)] for class_id in frame["class_id"]]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            len(paths), seed=SHUFFLE_SEED, reshuffle_each_iteration=True
        )

    augmentation = build_augmentation()
    dataset = dataset.map(
        lambda path, label: load_image(path, label, training, augmentation),
        num_parallel_calls=AUTOTUNE,
    )
    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def load_datasets() -> DatasetBundle:
    """Load all immutable splits with one label mapping derived from train.csv."""
    train_frame, validation_frame, test_frame = load_split_frames()
    class_to_index, index_to_class = build_class_mappings(train_frame)
    validate_split_contract(train_frame, validation_frame, test_frame, class_to_index)
    return DatasetBundle(
        train=create_dataset(train_frame, class_to_index, training=True),
        validation=create_dataset(validation_frame, class_to_index),
        test=create_dataset(test_frame, class_to_index),
        class_to_index=class_to_index,
        index_to_class=index_to_class,
    )
