"""Tests for the dataset loader interfaces (no real data required)."""

import pytest

from src.data_loader import (
    DATASET_SOURCES,
    LOADERS,
    DatasetNotAvailableError,
    QasperLoader,
    RAGTruthLoader,
    SummEvalLoader,
    get_loader,
)
from src.schemas import DatasetName


@pytest.mark.parametrize(
    "name, cls",
    [("qasper", QasperLoader), ("summeval", SummEvalLoader), ("ragtruth", RAGTruthLoader)],
)
def test_get_loader_returns_dataset_specific_loader(tmp_config, name, cls):
    loader = get_loader(name, tmp_config)
    assert isinstance(loader, cls)
    assert loader.dataset_name is DatasetName(name)
    assert loader.seed == tmp_config["random_seed"]
    assert str(loader.raw_dir).endswith(f"raw/{name}")


def test_get_loader_unknown_dataset(tmp_config):
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_loader("squad", tmp_config)


def test_every_dataset_has_documented_source():
    for name in LOADERS:
        assert DATASET_SOURCES[name]["homepage"].startswith("https://")
        assert DATASET_SOURCES[name]["paper"]


def test_missing_data_raises_helpful_error_and_never_downloads(tmp_config):
    loader = get_loader("ragtruth", tmp_config)
    assert not loader.is_available()
    with pytest.raises(DatasetNotAvailableError, match="Download it manually"):
        loader.load()


def test_gitkeep_does_not_count_as_data(tmp_config):
    loader = get_loader("qasper", tmp_config)
    loader.raw_dir.mkdir(parents=True)
    (loader.raw_dir / ".gitkeep").touch()
    assert not loader.is_available()
    (loader.raw_dir / "qasper-dev-v0.3.json").write_text("{}")
    assert loader.is_available()


def test_dataset_specific_parsing_is_placeholder(tmp_config):
    """Parsing is intentionally unimplemented until the dataset notebooks."""
    loader = get_loader("summeval", tmp_config)
    loader.raw_dir.mkdir(parents=True)
    (loader.raw_dir / "file.jsonl").write_text("")
    with pytest.raises(NotImplementedError):
        loader.load()


def test_sampling_uses_configured_seed_and_size(tmp_config):
    """Exercise the shared load() flow with a stub subclass."""

    class StubLoader(QasperLoader):
        def load_raw(self):
            return list(range(50))

        def to_records(self, raw):
            return raw

    tmp_config["datasets"]["qasper"]["sample_size"] = 5
    loader = StubLoader.from_config(tmp_config)
    loader.raw_dir.mkdir(parents=True)
    (loader.raw_dir / "data.json").write_text("{}")

    first, second = loader.load(), loader.load()
    assert len(first) == 5 and first == second
    assert len(loader.load(sample_size=10)) == 10
