#!/usr/bin/env python3
import os
import sys
import csv
import argparse
import tempfile
import zipfile
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple
import cv2
import numpy as np
from preprocess import (
    CLASSES_FILE, MODEL_FILE, load_class_names, load_image, preprocess)
from train import MIN_ACCURACY, Sample, load_arrays, warn

if TYPE_CHECKING:
    # Only for the annotations: the real import is done in load_learnings()
    import keras

DEFAULT_MODEL = "leaffliction.zip"


class Prediction(NamedTuple):
    """The answer of the model for one image."""
    class_name: str
    confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the disease of a leaf from a photo.",
        epilog="Examples: ./predict.py './leaves/images/Apple_rust/"
               "image (1).JPG'   |   ./predict.py --validate validation.csv")

    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "image", nargs="?",
        help="path of the leaf image to classify")
    target.add_argument(
        "--validate", metavar="CSV",
        help="predict every image of this CSV (path,label), written by "
             "train, and print the accuracy")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="zip written by train (default: %(default)s)")
    parser.add_argument(
        "--no-display", action="store_true",
        help="print the prediction without opening a window")
    return parser.parse_args()


def load_learnings(zip_path: str) -> tuple["keras.Model", list[str]]:
    """Read the model and the class names from the zip written by train."""
    import keras

    if not zipfile.is_zipfile(zip_path):
        raise ValueError(
            f"'{zip_path}' is not a zip written by train "
            "(run ./train.py first, or give --model).")

    with tempfile.TemporaryDirectory() as tmp_dir:
        with zipfile.ZipFile(zip_path) as archive:
            for name in (MODEL_FILE, CLASSES_FILE):
                try:
                    archive.extract(name, tmp_dir)
                except KeyError:
                    raise ValueError(
                        f"'{zip_path}' does not contain {name}.") from None
        # Loaded in memory before the temporary directory is deleted
        model = keras.models.load_model(os.path.join(tmp_dir, MODEL_FILE))
        class_names = load_class_names(tmp_dir)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            f"the model has {model.output_shape[-1]} outputs but "
            f"{CLASSES_FILE} lists {len(class_names)} classes.")
    return model, class_names


def predict_arrays(
    model: "keras.Model",
    class_names: list[str],
    images: np.ndarray
) -> list[Prediction]:
    """Return one Prediction per preprocessed image of `images`."""
    probabilities = model.predict(images, verbose=0)
    best = probabilities.argmax(axis=1)
    return [
        Prediction(class_names[index], float(probs[index]))
        for index, probs in zip(best, probabilities)]


def predict_image(
    model: "keras.Model",
    class_names: list[str],
    image_rgb: np.ndarray
) -> Prediction:
    """Return the Prediction for one RGB image, as read by load_image."""
    # The model expects a batch: (1, height, width, 3) for one image
    batch = preprocess(image_rgb)[np.newaxis]
    return predict_arrays(model, class_names, batch)[0]


def transformed_image(image_rgb: np.ndarray) -> np.ndarray:
    """Return the leaf alone on a white background (PlantCV mask), RGB."""
    # Imported here: PlantCV takes a second to load and is only needed
    # for the display
    import Transformation

    # Transformation works in BGR, like OpenCV and PlantCV
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask = Transformation.create_mask_step(image_bgr)
    masked_bgr = Transformation.mask_step(image_bgr, mask)
    return cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB)


def display(
    path: str,
    image_rgb: np.ndarray,
    prediction: Prediction
) -> None:
    """Show the original and the transformed image, with the prediction."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.5))
    fig.suptitle(os.path.basename(path))
    for ax, img, title in (
        (left, image_rgb, "Original"),
        (right, transformed_image(image_rgb), "Transformed"),
    ):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.text(
        0.5, 0.04,
        f"Class predicted: {prediction.class_name} "
        f"({prediction.confidence:.1%})",
        ha="center", fontsize=15, fontweight="bold", color="darkgreen")
    plt.show()


def read_validation_csv(path: str, class_names: list[str]) -> list[Sample]:
    """Read the CSV written by train (path,label) as a list of Sample."""
    class_to_index = {name: i for i, name in enumerate(class_names)}
    samples = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] not in class_to_index:
                raise ValueError(
                    f"unknown class '{row['label']}' in {path} "
                    "(the CSV and the zip come from different trainings?).")
            samples.append(Sample(row["path"], class_to_index[row["label"]]))
    if not samples:
        raise ValueError(f"'{path}' does not contain any image.")
    return samples


def validate(
    model: "keras.Model",
    class_names: list[str],
    csv_path: str
) -> float:
    """Predict every image of csv_path, print the results, return accuracy."""
    samples = read_validation_csv(csv_path, class_names)
    images, _ = load_arrays(samples)
    predictions = predict_arrays(model, class_names, images)

    totals: Counter[str] = Counter()
    corrects: Counter[str] = Counter()
    for sample, prediction in zip(samples, predictions):
        true_name = class_names[sample.label]
        totals[true_name] += 1
        if prediction.class_name == true_name:
            corrects[true_name] += 1

    width = max(len(name) for name in [*class_names, "Total"])
    print(f"  {'Class':<{width}}  {'Correct':>7}  {'Images':>6}  "
          f"{'Accuracy':>8}")
    for name in class_names:
        if totals[name]:
            print(f"  {name:<{width}}  {corrects[name]:>7}  "
                  f"{totals[name]:>6}  {corrects[name] / totals[name]:>8.1%}")
    correct, total = sum(corrects.values()), len(samples)
    accuracy = correct / total
    print(f"  {'Total':<{width}}  {correct:>7}  {total:>6}  {accuracy:>8.2%}")

    if accuracy < MIN_ACCURACY:
        warn(f"accuracy is below {MIN_ACCURACY:.0%}.")
    return accuracy


def main() -> None:
    args = parse_args()
    try:
        model, class_names = load_learnings(args.model)
        if args.validate:
            validate(model, class_names, args.validate)
            return
        image_rgb = load_image(args.image)
        prediction = predict_image(model, class_names, image_rgb)
        print(f"Class predicted: {prediction.class_name} "
              f"({prediction.confidence:.1%})")
        if not args.no_display:
            display(args.image, image_rgb, prediction)
    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
