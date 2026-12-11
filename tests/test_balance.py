from collections import Counter
from pathlib import Path

import pytest

import train
from train import VARIANTS, Sample


# ---------------------------------------------------------------------------
# variants_per_image
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_images, deficit, expected", [
    (4, 10, [3, 3, 2, 2]),
    (3, 0, [0, 0, 0]),
    (5, 2, [1, 1, 0, 0, 0]),
    (2, 20, [6, 6]),
])
def test_variants_per_image(
    n_images: int, deficit: int, expected: list[int]
) -> None:
    assert train.variants_per_image(n_images, deficit) == expected


@pytest.mark.parametrize("n_images, deficit", [(7, 23), (275, 1365), (1, 6)])
def test_variants_per_image_is_even_and_capped(
    n_images: int, deficit: int
) -> None:
    counts = train.variants_per_image(n_images, deficit)
    assert len(counts) == n_images
    assert sum(counts) == min(deficit, n_images * len(VARIANTS))
    assert max(counts) - min(counts) <= 1
    assert max(counts) <= len(VARIANTS)


# ---------------------------------------------------------------------------
# augment_image
# ---------------------------------------------------------------------------
def test_augment_image_writes_only_requested_variants(
    leaf_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    paths = train.augment_image(str(leaf_path), ["Flip", "Rotation"], str(out))

    assert sorted(Path(p).name for p in paths) == [
        "leaf_Flip.JPG", "leaf_Rotation.JPG"]
    assert sorted(f.name for f in out.iterdir()) == [
        "leaf_Flip.JPG", "leaf_Rotation.JPG"]
    assert all(train.original_name(p) == "leaf" for p in paths)


# ---------------------------------------------------------------------------
# balance_train
# ---------------------------------------------------------------------------
@pytest.fixture
def train_set(
    dataset_dir: tuple[Path, dict[str, int]]
) -> tuple[list[Sample], list[str]]:
    """All images of the mini dataset (3 / 2 / 1 per class) as train."""
    root, _ = dataset_dir
    samples, class_to_index = train.load_dataset(str(root))
    return samples, list(class_to_index)


def test_balance_reaches_biggest_class(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    balanced = train.balance_train(
        samples, class_names, str(tmp_path / "aug"), seed=42)

    counts = Counter(s.label for s in balanced)
    assert set(counts.values()) == {3}


def test_balance_keeps_originals_and_writes_new_files(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    out = tmp_path / "aug"
    balanced = train.balance_train(samples, class_names, str(out), seed=42)

    assert balanced[:len(samples)] == samples
    new = balanced[len(samples):]
    assert len(new) == 1 + 2  # Apple_rust needs 1, Grape_Esca needs 2
    for sample in new:
        path = Path(sample.path)
        assert path.is_file()
        assert path.parent == out / class_names[sample.label]
        assert path.stem.endswith(train.AUGMENTATION_SUFFIXES)


def test_balance_variants_of_one_image_are_different(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    balanced = train.balance_train(
        samples, class_names, str(tmp_path / "aug"), seed=42)

    esca = class_names.index("Grape_Esca")
    names = [Path(s.path).name for s in balanced[len(samples):]
             if s.label == esca]
    assert len(names) == len(set(names)) == 2


def test_balance_is_reproducible(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    a = train.balance_train(samples, class_names, str(tmp_path / "a"), 7)
    b = train.balance_train(samples, class_names, str(tmp_path / "b"), 7)
    assert [Path(s.path).name for s in a] == [Path(s.path).name for s in b]


def test_balance_clears_previous_run(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    out = tmp_path / "aug"
    stale = out / "Apple_rust" / "old_Mirror.JPG"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")

    train.balance_train(samples, class_names, str(out), seed=42)
    assert not stale.exists()


def test_balance_warns_when_class_too_small(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from conftest import make_leaf_image

    paths = []
    for i in range(8):
        p = tmp_path / "big" / f"image ({i}).JPG"
        p.parent.mkdir(exist_ok=True)
        make_leaf_image().save(p)
        paths.append(Sample(str(p), 0))
    small = tmp_path / "small" / "image (0).JPG"
    small.parent.mkdir()
    make_leaf_image().save(small)
    paths.append(Sample(str(small), 1))

    balanced = train.balance_train(
        paths, ["big", "small"], str(tmp_path / "aug"), seed=0)

    # 1 original + 6 variants max: 7 < 8
    assert Counter(s.label for s in balanced)[1] == 7
    assert "small" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# check_output_dir
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("output", ["images", "images/aug", "."])
def test_check_output_dir_refuses_overlap(tmp_path: Path, output: str) -> None:
    (tmp_path / "images").mkdir()
    with pytest.raises(ValueError):
        train.check_output_dir(
            str(tmp_path / "images"), str(tmp_path / output))


@pytest.mark.parametrize("output", ["aug", "images_aug"])
def test_check_output_dir_accepts_outside(tmp_path: Path, output: str) -> None:
    (tmp_path / "images").mkdir()
    train.check_output_dir(str(tmp_path / "images"), str(tmp_path / output))
