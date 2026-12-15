from collections import Counter
from pathlib import Path

import pytest

import train
from train import Sample


# ---------------------------------------------------------------------------
# original_name
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "Apple_rust/image (1).JPG",
    "Apple_rust/image (1)_Original.JPG",
    "Apple_rust/image (1)_Mirror_3.JPG",
    "Apple_rust/image (1)_Projective_120.JPG",
])
def test_original_name_strips_augmentation_suffix(path: str) -> None:
    assert train.original_name(path) == "image (1)"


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


def test_balance_writes_every_image_in_output_dir(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    out = tmp_path / "aug"
    balanced = train.balance_train(samples, class_names, str(out), seed=42)

    assert len(balanced) == 3 * 3
    for sample in balanced:
        path = Path(sample.path)
        assert path.is_file()
        assert path.parent == out / class_names[sample.label]
    # Every original is kept, as a copy
    originals = {(s.label, train.original_name(s.path)) for s in samples}
    copies = {(s.label, train.original_name(s.path)) for s in balanced
              if s.path.endswith("_Original.JPG")}
    assert copies == originals


def test_balance_generated_names_are_unique(
    train_set: tuple[list[Sample], list[str]], tmp_path: Path
) -> None:
    samples, class_names = train_set
    balanced = train.balance_train(
        samples, class_names, str(tmp_path / "aug"), seed=42)

    esca = class_names.index("Grape_Esca")
    names = [Path(s.path).name for s in balanced if s.label == esca]
    assert len(names) == len(set(names)) == 3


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


def test_balance_reaches_target_with_a_single_image(tmp_path: Path) -> None:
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

    assert Counter(s.label for s in balanced) == {0: 8, 1: 8}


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
