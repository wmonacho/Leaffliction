#!/usr/bin/env python3
import os
import sys
import csv
import argparse
import random
import shutil
import tempfile
import zipfile
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple
import numpy as np
from PIL import Image
import Augmentation
from preprocess import (
    CLASSES_FILE, IMG_SIZE, MODEL_FILE,
    load_image, preprocess, save_class_names)

if TYPE_CHECKING:
    # Only for the annotations: the real import is done in build_model()
    import keras

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_CLASSES = 2
MIN_VAL_IMAGES = 100
MIN_ACCURACY = 0.90
# Keys of Augmentation.process(), except "Original": the new images
VARIANTS = (
    "Mirror", "Flip", "Posterize", "Contrast", "Rotation", "Projective")
# Suffixes added by Augmentation.process() to the original file name
AUGMENTATION_SUFFIXES = tuple(f"_{name}" for name in ("Original", *VARIANTS))


class Sample(NamedTuple):
    """One image of the dataset."""
    path: str
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a leaf disease classification model.",
        epilog="Example: ./train.py ./leaves/images/")

    parser.add_argument(
        "source",
        help="directory containing one subdirectory of images per class")
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="number of passes over the dataset (default: %(default)s)")
    parser.add_argument(
        "--output", default="leaffliction.zip",
        help="name of the output zip (default: %(default)s)")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="random seed (default: %(default)s)")
    parser.add_argument(
        "--val-ratio", type=float, default=0.2,
        help="share of images kept for validation (default: %(default)s)")
    parser.add_argument(
        "--val-file", default="validation.csv",
        help="CSV file listing the validation images "
             "(default: %(default)s)")
    parser.add_argument(
        "--augmented-dir", default="augmented_directory",
        help="directory where the images generated to balance the "
             "training set are written (default: %(default)s)")

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.seed < 0:
        parser.error("--seed must be a positive number.")
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be strictly between 0 and 1.")

    return args


def warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)


def is_readable_image(path: str) -> bool:
    """Return True if the file is a readable image, False otherwise."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception as e:
        warn(f"unreadable image skipped: {path} ({e})")
        return False


def is_image_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


def scan_class_dir(class_dir: str) -> list[str]:
    """Return the paths of the valid images of a class directory."""
    paths = []
    for root, _, files in os.walk(class_dir):
        for filename in sorted(files):
            path = os.path.join(root, filename)
            if is_image_file(filename) and is_readable_image(path):
                paths.append(path)
    return paths


def list_class_dirs(source: str) -> list[str]:
    """Return the subdirectories of source, sorted (= class order)."""
    if not os.path.isdir(source):
        raise ValueError(f"'{source}' is not a valid directory.")

    class_dirs = sorted(
        d for d in os.listdir(source)
        if os.path.isdir(os.path.join(source, d)))
    if not class_dirs:
        raise ValueError(f"'{source}' does not contain any subdirectory.")
    return class_dirs


def load_dataset(source: str) -> tuple[list[Sample], dict[str, int]]:
    """Scan source and return (samples, class_to_index).

    samples        : list of Sample(path, label)
    class_to_index : dict {class_name: index}

    Raise ValueError with a clear message if the dataset is unusable.
    """
    paths_by_class: dict[str, list[str]] = {}
    for class_name in list_class_dirs(source):
        paths = scan_class_dir(os.path.join(source, class_name))
        if paths:
            paths_by_class[class_name] = paths
        else:
            warn(f"class '{class_name}' contains no image, skipped.")

    if not paths_by_class:
        raise ValueError(f"'{source}' does not contain any valid image.")
    if len(paths_by_class) < MIN_CLASSES:
        raise ValueError(
            f"the dataset must contain at least {MIN_CLASSES} classes "
            f"(found: {', '.join(paths_by_class)}).")

    class_to_index = {name: i for i, name in enumerate(paths_by_class)}
    samples = [
        Sample(path, class_to_index[name])
        for name, paths in paths_by_class.items()
        for path in paths]
    return samples, class_to_index


def split_dataset(
    samples: list[Sample],
    val_ratio: float,
    seed: int
) -> tuple[list[Sample], list[Sample]]:
    """Split samples into (train, val), class by class.

    Each class keeps the same proportion of images in validation.
    The same seed always gives the same split.
    """
    paths_by_label: dict[int, list[str]] = {}
    for sample in samples:
        paths_by_label.setdefault(sample.label, []).append(sample.path)

    # Local generator, so the global random state is left untouched
    rng = random.Random(seed)
    train: list[Sample] = []
    val: list[Sample] = []
    for label, paths in paths_by_label.items():
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * val_ratio))
        val += [Sample(path, label) for path in paths[:n_val]]
        train += [Sample(path, label) for path in paths[n_val:]]
    return train, val


def original_name(path: str) -> str:
    """Return the image name without extension or augmentation suffix.

    "Apple_rust/image (1)_Mirror.JPG" -> "image (1)"
    """
    name = os.path.splitext(os.path.basename(path))[0]
    for suffix in AUGMENTATION_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def check_no_leak(train: list[Sample], val: list[Sample]) -> None:
    """Raise ValueError if an image, or a variant of it, is in both sets."""
    train_keys = {(s.label, original_name(s.path)) for s in train}
    val_keys = {(s.label, original_name(s.path)) for s in val}
    leaks = train_keys & val_keys
    if leaks:
        examples = ", ".join(sorted(name for _, name in leaks)[:3])
        raise ValueError(
            f"{len(leaks)} image(s) present in both train and validation "
            f"(e.g. {examples}). Run train on the original images, "
            "not on an augmented directory.")


def check_val_size(val: list[Sample]) -> None:
    if len(val) < MIN_VAL_IMAGES:
        raise ValueError(
            f"the validation set has {len(val)} images, at least "
            f"{MIN_VAL_IMAGES} are required (increase --val-ratio "
            "or use a bigger dataset).")


def variants_per_image(n_images: int, deficit: int) -> list[int]:
    """Spread `deficit` new images over `n_images` originals.

    The split is as even as possible, and no image gets more than
    len(VARIANTS) variants (it only has that many).

    variants_per_image(4, 10)  -> [3, 3, 2, 2]
    variants_per_image(2, 20)  -> [6, 6]   (capped: only 12 possible)
    variants_per_image(3, 0)   -> [0, 0, 0]
    """
    deficit = min(deficit, n_images * len(VARIANTS))
    base, extra = divmod(deficit, n_images)
    return [base + 1 if i < extra else base for i in range(n_images)]


def augment_image(path: str, names: list[str], class_dir: str) -> list[str]:
    """Write the variants `names` of the image `path` into class_dir.

    Return the paths of the written files.
    "Apple_rust/image (1).JPG", ["Flip"] -> ["<class_dir>/image (1)_Flip.JPG"]
    """
    name_without_ext, ext = os.path.splitext(os.path.basename(path))
    selected = {
        name: img
        for name, img in Augmentation.process(path).items()
        if name in names}
    Augmentation.save_transformations(
        selected, name_without_ext, ext, class_dir)
    return [
        os.path.join(class_dir, f"{name_without_ext}_{name}{ext}")
        for name in selected]


def balance_train(
    train: list[Sample],
    class_names: list[str],
    output_dir: str,
    seed: int
) -> list[Sample]:
    """Add augmented images so that every class has as many training
    images as the biggest one.

    Only the training set is augmented, after the split: the validation
    set must contain original images only.
    The generated images go to output_dir/<class_name>/.
    Return the original samples plus the new ones.
    """
    # Images of a previous run must not stay in the directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    paths_by_label: dict[int, list[str]] = {}
    for sample in train:
        paths_by_label.setdefault(sample.label, []).append(sample.path)
    target = max(len(paths) for paths in paths_by_label.values())

    # Local generator, so the global random state is left untouched
    rng = random.Random(seed)
    new_samples: list[Sample] = []
    for label, paths in paths_by_label.items():
        class_dir = os.path.join(output_dir, class_names[label])
        counts = variants_per_image(len(paths), target - len(paths))
        for path, count in zip(paths, counts):
            if count == 0:
                continue
            names = rng.sample(VARIANTS, count)
            new_samples += [
                Sample(new_path, label)
                for new_path in augment_image(path, names, class_dir)]

        reached = len(paths) + sum(counts)
        if reached < target:
            warn(f"class '{class_names[label]}' only reaches {reached} "
                 f"training images out of {target} "
                 f"({len(VARIANTS)} variants max per image).")
    return train + new_samples


def check_output_dir(source: str, output_dir: str) -> None:
    """Raise ValueError if output_dir and source overlap.

    balance_train() deletes output_dir: it must never contain the
    dataset, nor be inside it.
    """
    source = os.path.realpath(source)
    output_dir = os.path.realpath(output_dir)
    if os.path.commonpath([source, output_dir]) in (source, output_dir):
        raise ValueError(
            f"--augmented-dir '{output_dir}' overlaps the dataset "
            f"'{source}': choose a directory outside of it.")


def load_arrays(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess every image of samples.

    Return (images, labels):
      images : float32 array of shape (N, height, width, 3), values in [0, 1]
      labels : int64 array of shape (N,)
    """
    width, height = IMG_SIZE
    # Allocated once and filled in place: building a list of images then
    # calling np.stack() would need twice the memory for a moment
    images = np.empty((len(samples), height, width, 3), dtype=np.float32)
    for i, sample in enumerate(samples):
        images[i] = preprocess(load_image(sample.path))
    labels = np.array([sample.label for sample in samples], dtype=np.int64)
    return images, labels


def build_model(n_classes: int) -> "keras.Model":
    """Return a compiled CNN that classifies IMG_SIZE RGB images."""
    # Imported here: TensorFlow takes seconds to load, and the rest of
    # this file (and its tests) does not need it.
    # Keras 3 runs on top of TensorFlow (its default backend)
    import keras
    from keras import layers

    width, height = IMG_SIZE
    model = keras.Sequential([
        keras.Input(shape=(height, width, 3)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model


def train_model(
    images: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    epochs: int,
    seed: int
) -> "keras.Model":
    """Build a model and train it on (images, labels)."""
    import keras

    # Same seed -> same initial weights and same shuffling
    keras.utils.set_random_seed(seed)
    model = build_model(n_classes)
    model.fit(images, labels, epochs=epochs, shuffle=True)
    return model


def evaluate_model(
    model: "keras.Model",
    images: np.ndarray,
    labels: np.ndarray
) -> float:
    """Return the accuracy of model on (images, labels), and print it."""
    _, accuracy = model.evaluate(images, labels, verbose=0)
    print(f"Validation accuracy: {accuracy:.2%} on {len(labels)} images")
    if accuracy < MIN_ACCURACY:
        warn(f"accuracy is below {MIN_ACCURACY:.0%}: "
             "try more --epochs.")
    return accuracy


def save_learnings(
    model: "keras.Model",
    class_names: list[str],
    val_file: str,
    augmented_dir: str,
    output: str
) -> None:
    """Write the zip: model, class names, validation list, new images.

    leaffliction.zip
    ├── model.keras
    ├── classes.json
    ├── validation.csv
    └── augmented_directory/<class_name>/<image>_<Variant>.JPG
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        model.save(os.path.join(tmp_dir, MODEL_FILE))
        save_class_names(class_names, tmp_dir)

        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(os.path.join(tmp_dir, MODEL_FILE), MODEL_FILE)
            archive.write(os.path.join(tmp_dir, CLASSES_FILE), CLASSES_FILE)
            archive.write(val_file, os.path.basename(val_file))
            images_root = os.path.basename(os.path.normpath(augmented_dir))
            for root, _, files in os.walk(augmented_dir):
                for filename in sorted(files):
                    path = os.path.join(root, filename)
                    rel_path = os.path.relpath(path, augmented_dir)
                    archive.write(path, os.path.join(images_root, rel_path))


def save_split(
    samples: list[Sample],
    class_names: list[str],
    path: str
) -> None:
    """Write samples to a CSV file with the columns path,label."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        for sample in samples:
            writer.writerow([sample.path, class_names[sample.label]])


def print_split_summary(
    train: list[Sample],
    val: list[Sample],
    class_to_index: dict[str, int]
) -> None:
    train_counts = Counter(s.label for s in train)
    val_counts = Counter(s.label for s in val)
    width = max(len(name) for name in [*class_to_index, "Total"])

    print(f"{len(class_to_index)} classes, "
          f"{len(train) + len(val)} images:")
    print(f"  {'Class':<{width}}  {'Train':>6}  {'Val':>6}")
    for name, index in class_to_index.items():
        print(f"  {name:<{width}}  {train_counts[index]:>6}  "
              f"{val_counts[index]:>6}")
    print(f"  {'Total':<{width}}  {len(train):>6}  {len(val):>6}")


def main() -> None:
    args = parse_args()
    try:
        check_output_dir(args.source, args.augmented_dir)
        samples, class_to_index = load_dataset(args.source)
        class_names = list(class_to_index)
        train, val = split_dataset(samples, args.val_ratio, args.seed)
        check_no_leak(train, val)
        check_val_size(val)
        save_split(val, class_names, args.val_file)
        train = balance_train(
            train, class_names, args.augmented_dir, args.seed)
        print_split_summary(train, val, class_to_index)

        print("Loading images...")
        train_images, train_labels = load_arrays(train)
        val_images, val_labels = load_arrays(val)

        model = train_model(
            train_images, train_labels, len(class_names),
            args.epochs, args.seed)
        evaluate_model(model, val_images, val_labels)
        save_learnings(
            model, class_names, args.val_file, args.augmented_dir,
            args.output)
    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Learnings saved to {args.output}")


if __name__ == "__main__":
    main()
