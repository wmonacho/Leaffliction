import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import predict
import train
from preprocess import load_image

# Every test here loads TensorFlow (and some PlantCV)
pytestmark = pytest.mark.slow

CLASSES = ["Black", "White"]


@pytest.fixture(scope="module")
def learnings(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A real zip written by train: a model that tells black from white.

    Built once for the whole file (training takes a few seconds).
    """
    root = tmp_path_factory.mktemp("learnings")
    paths = []
    for label, color in enumerate((0, 255)):
        for i in range(4):
            path = root / "images" / CLASSES[label] / f"image ({i}).JPG"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (color,) * 3).save(path)
            paths.append(train.Sample(str(path), label))

    images, labels = train.load_arrays(paths)
    model = train.train_model(images, labels, 2, epochs=8, seed=0)

    val_csv = root / "validation.csv"
    train.save_split(paths, CLASSES, str(val_csv))
    aug = root / "augmented_directory"
    aug.mkdir()
    zip_path = root / "leaffliction.zip"
    train.save_learnings(model, CLASSES, str(val_csv), str(aug),
                         str(zip_path))
    return {"zip": zip_path, "csv": val_csv, "root": root,
            "black": Path(paths[0].path), "white": Path(paths[-1].path)}


# ---------------------------------------------------------------------------
# load_learnings
# ---------------------------------------------------------------------------
def test_load_learnings(learnings: dict[str, Path]) -> None:
    model, class_names = predict.load_learnings(str(learnings["zip"]))
    assert class_names == CLASSES
    assert model.output_shape == (None, 2)


def test_load_learnings_not_a_zip(tmp_path: Path) -> None:
    fake = tmp_path / "fake.zip"
    fake.write_text("not a zip")
    with pytest.raises(ValueError, match="not a zip"):
        predict.load_learnings(str(fake))


def test_load_learnings_missing_file(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete, "w") as archive:
        archive.writestr("classes.json", "[]")
    with pytest.raises(ValueError, match="model.keras"):
        predict.load_learnings(str(incomplete))


# ---------------------------------------------------------------------------
# predict_image / predict_arrays
# ---------------------------------------------------------------------------
def test_predict_image(learnings: dict[str, Path]) -> None:
    model, class_names = predict.load_learnings(str(learnings["zip"]))

    black = predict.predict_image(
        model, class_names, load_image(str(learnings["black"])))
    white = predict.predict_image(
        model, class_names, load_image(str(learnings["white"])))

    assert black.class_name == "Black"
    assert white.class_name == "White"
    assert 0.5 < black.confidence <= 1.0


def test_predict_arrays_one_per_image(learnings: dict[str, Path]) -> None:
    model, class_names = predict.load_learnings(str(learnings["zip"]))
    images = np.zeros((3, 128, 128, 3), dtype=np.float32)
    assert len(predict.predict_arrays(model, class_names, images)) == 3


# ---------------------------------------------------------------------------
# transformed_image (PlantCV)
# ---------------------------------------------------------------------------
def test_transformed_image_whitens_background(leaf_path: Path) -> None:
    image = load_image(str(leaf_path))
    transformed = predict.transformed_image(image)

    assert transformed.shape == image.shape
    assert transformed.dtype == np.uint8
    assert tuple(transformed[0, 0]) == (255, 255, 255)  # corner = background
    h, w = image.shape[:2]
    assert tuple(transformed[h // 2, w // 2]) != (255, 255, 255)  # leaf


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------
def test_validate(
    learnings: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    model, class_names = predict.load_learnings(str(learnings["zip"]))

    accuracy = predict.validate(model, class_names, str(learnings["csv"]))

    assert accuracy == 1.0
    out = capsys.readouterr().out
    assert "Total" in out and "100.00%" in out


def test_validate_unknown_class(
    learnings: dict[str, Path], tmp_path: Path
) -> None:
    model, class_names = predict.load_learnings(str(learnings["zip"]))
    csv_path = tmp_path / "other.csv"
    csv_path.write_text(f"path,label\n{learnings['black']},Grape_Esca\n")
    with pytest.raises(ValueError, match="unknown class"):
        predict.validate(model, class_names, str(csv_path))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["predict.py", *args])
    predict.main()


def test_main_prints_prediction(
    learnings: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    run_main(monkeypatch, str(learnings["white"]),
             "--model", str(learnings["zip"]), "--no-display")
    assert "Class predicted: White" in capsys.readouterr().out


def test_main_display_shows_both_images(
    learnings: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    run_main(monkeypatch, str(learnings["black"]),
             "--model", str(learnings["zip"]))

    fig = shown[0]
    titles = [ax.get_title() for ax in fig.axes]
    assert titles == ["Original", "Transformed"]
    assert any("Class predicted: Black" in t.get_text() for t in fig.texts)
    plt.close(fig)


def test_main_validate(
    learnings: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    run_main(monkeypatch, "--validate", str(learnings["csv"]),
             "--model", str(learnings["zip"]))
    assert "100.00%" in capsys.readouterr().out


def test_main_missing_zip_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, "leaf.JPG",
                 "--model", str(tmp_path / "missing.zip"))
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("Error:")


def test_main_unreadable_image_exits_1(
    learnings: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "bad.JPG"
    bad.write_bytes(b"not an image")
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, str(bad), "--model", str(learnings["zip"]),
                 "--no-display")
    assert exc.value.code == 1


def test_main_needs_image_or_validate(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch)
    assert exc.value.code == 2  # argparse usage error
