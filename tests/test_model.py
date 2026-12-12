from pathlib import Path

import numpy as np
import pytest

import train
from preprocess import IMG_SIZE

WIDTH, HEIGHT = IMG_SIZE


# ---------------------------------------------------------------------------
# load_arrays
# ---------------------------------------------------------------------------
@pytest.fixture
def samples(dataset_dir: tuple[Path, dict[str, int]]) -> list[train.Sample]:
    root, _ = dataset_dir
    samples, _ = train.load_dataset(str(root))
    return samples


def test_load_arrays_shapes_and_types(samples: list[train.Sample]) -> None:
    images, labels = train.load_arrays(samples)

    assert images.shape == (len(samples), HEIGHT, WIDTH, 3)
    assert images.dtype == np.float32
    assert labels.shape == (len(samples),)
    assert labels.dtype == np.int64


def test_load_arrays_values(samples: list[train.Sample]) -> None:
    images, labels = train.load_arrays(samples)

    assert 0.0 <= images.min() and images.max() <= 1.0
    assert labels.tolist() == [s.label for s in samples]


def test_load_arrays_unreadable_image(tmp_path: Path) -> None:
    bad = tmp_path / "bad.JPG"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        train.load_arrays([train.Sample(str(bad), 0)])


# ---------------------------------------------------------------------------
# build_model (loads TensorFlow: a few seconds)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_build_model_output() -> None:
    model = train.build_model(n_classes=5)
    batch = np.random.rand(2, HEIGHT, WIDTH, 3).astype(np.float32)

    probs = model.predict(batch, verbose=0)

    assert probs.shape == (2, 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.slow
def test_build_model_can_learn() -> None:
    """Two classes that are trivial to tell apart: black vs white images."""
    model = train.build_model(n_classes=2)
    images = np.concatenate([
        np.zeros((16, HEIGHT, WIDTH, 3), dtype=np.float32),
        np.ones((16, HEIGHT, WIDTH, 3), dtype=np.float32)])
    labels = np.array([0] * 16 + [1] * 16)

    model.fit(images, labels, epochs=5, verbose=0)
    _, accuracy = model.evaluate(images, labels, verbose=0)

    assert accuracy == 1.0


# ---------------------------------------------------------------------------
# train_model / evaluate_model / save_learnings / main (TensorFlow: slow)
# ---------------------------------------------------------------------------
def black_and_white(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n black images (label 0) then n white images (label 1)."""
    images = np.concatenate([
        np.zeros((n, HEIGHT, WIDTH, 3), dtype=np.float32),
        np.ones((n, HEIGHT, WIDTH, 3), dtype=np.float32)])
    return images, np.array([0] * n + [1] * n)


@pytest.mark.slow
def test_train_and_evaluate(capsys: pytest.CaptureFixture[str]) -> None:
    images, labels = black_and_white(16)
    model = train.train_model(images, labels, 2, epochs=5, seed=0)

    accuracy = train.evaluate_model(model, images, labels)

    assert accuracy == 1.0
    assert "Validation accuracy: 100.00%" in capsys.readouterr().out


@pytest.mark.slow
def test_evaluate_warns_below_min_accuracy(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    images, labels = black_and_white(4)
    # Unreachable threshold: whatever the accuracy, it is below
    monkeypatch.setattr(train, "MIN_ACCURACY", 1.01)

    train.evaluate_model(train.build_model(2), images, labels)

    assert "below" in capsys.readouterr().err


@pytest.mark.slow
def test_save_learnings_zip_content(tmp_path: Path) -> None:
    import zipfile

    aug = tmp_path / "augmented_directory"
    (aug / "Apple_rust").mkdir(parents=True)
    (aug / "Apple_rust" / "image (1)_Flip.JPG").write_bytes(b"jpg")
    val_file = tmp_path / "validation.csv"
    val_file.write_text("path,label\n")
    output = tmp_path / "out.zip"

    train.save_learnings(
        train.build_model(2), ["Apple_healthy", "Apple_rust"],
        str(val_file), str(aug), str(output))

    with zipfile.ZipFile(output) as archive:
        assert sorted(archive.namelist()) == [
            "augmented_directory/Apple_rust/image (1)_Flip.JPG",
            "classes.json", "model.keras", "validation.csv"]
        assert archive.read("classes.json").decode().count("Apple") == 2


@pytest.mark.slow
def test_main_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole program on a tiny dataset: it must produce a usable zip."""
    import json
    import sys
    import zipfile
    import keras
    from conftest import make_leaf_image

    source = tmp_path / "images"
    for name, n in {"Apple_healthy": 6, "Apple_rust": 3}.items():
        (source / name).mkdir(parents=True)
        for i in range(n):
            make_leaf_image().save(source / name / f"image ({i}).JPG")
    out = tmp_path / "out"
    monkeypatch.setattr(train, "MIN_VAL_IMAGES", 1)
    monkeypatch.setattr(sys, "argv", [
        "train.py", str(source), "--epochs", "1",
        "--output", str(out / "l.zip"),
        "--val-file", str(out / "val.csv"),
        "--augmented-dir", str(out / "aug")])
    out.mkdir()

    train.main()

    with zipfile.ZipFile(out / "l.zip") as archive:
        names = archive.namelist()
        assert json.loads(archive.read("classes.json")) == [
            "Apple_healthy", "Apple_rust"]
        archive.extract("model.keras", tmp_path)
    assert {"model.keras", "classes.json", "val.csv"} <= set(names)
    assert any(n.startswith("aug/Apple_rust/") for n in names)
    model = keras.models.load_model(tmp_path / "model.keras")
    assert model.output_shape == (None, 2)
