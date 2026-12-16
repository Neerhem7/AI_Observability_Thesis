"""Dataset loader interfaces for QASPER, SummEval and RAGTruth.

Each dataset has its own loader because the three datasets represent
different tasks and ship in different formats. All loaders share:

* paths taken from the YAML config (no hardcoded locations),
* reproducible sampling via the configured random seed,
* a strict "never download implicitly" policy: data must be placed in
  ``data/raw/<dataset>/`` deliberately (see ``DATASET_SOURCES``).

STATUS: QASPER parsing is implemented (``src/data/qasper_*.py``); SummEval
and RAGTruth parsing are still placeholders (notebooks 02-03).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.config import get_dataset_config
from src.preprocessing import deterministic_sample
from src.schemas import DatasetName, DatasetRecord, QasperRecord, RAGTruthRecord, SummEvalRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Official sources (verify versions/licences before downloading)
# ---------------------------------------------------------------------------
DATASET_SOURCES: dict[str, dict[str, str]] = {
    "qasper": {
        "paper": "Dasigi et al. (2021), 'A Dataset of Information-Seeking Questions "
        "and Answers Anchored in Research Papers', NAACL. arXiv:2105.03011",
        "homepage": "https://allenai.org/data/qasper",
        "huggingface": "https://huggingface.co/datasets/allenai/qasper",
        "notes": "Official release v0.3 (train/dev and test + official evaluator) is "
        "linked from the homepage. Download a pinned raw snapshot explicitly with: "
        "python -m src.data.qasper_pipeline download "
        "(Parquet export of the HF loading script; see src/data/qasper_loader.py).",
    },
    "summeval": {
        "paper": "Fabbri et al. (2021), 'SummEval: Re-evaluating Summarization "
        "Evaluation', TACL. arXiv:2007.12626",
        "homepage": "https://github.com/Yale-LILY/SummEval",
        "huggingface": "https://huggingface.co/datasets/mteb/summeval",
        "notes": "Human annotations: model_annotations.aligned.jsonl (16 systems x 100 "
        "CNN/DailyMail articles). Source articles are paired with the original CNN/DM "
        "stories using the official pair_data.py logic. Download and preprocess explicitly "
        "with: python -m src.data.summeval_pipeline download|preprocess "
        "(see src/data/summeval_loader.py).",
    },
    "ragtruth": {
        "paper": "Niu et al. (2024), 'RAGTruth: A Hallucination Corpus for Developing "
        "Trustworthy Retrieval-Augmented Language Models', ACL. arXiv:2401.00396",
        "homepage": "https://github.com/ParticleMedia/RAGTruth",
        "huggingface": "",
        "notes": "Data in dataset/source_info.jsonl (prompts/contexts) and "
        "dataset/response.jsonl (responses + span labels), joined on source_id. Download "
        "(commit-pinned, hash-verified) and preprocess explicitly with: "
        "python -m src.data.ragtruth.pipeline download|preprocess (see src/data/ragtruth/).",
    },
}


class DatasetNotAvailableError(FileNotFoundError):
    """Raised when a dataset has not been placed in its raw directory."""


# ---------------------------------------------------------------------------
# Base loader
# ---------------------------------------------------------------------------
class BaseDatasetLoader(ABC):
    """Common loader behaviour. Subclasses implement the dataset-specific parts."""

    dataset_name: DatasetName

    def __init__(
        self,
        raw_dir: Path,
        processed_dir: Path,
        seed: int,
        split: str | None = None,
        sample_size: int | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.seed = seed
        self.split = split
        self.sample_size = sample_size

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BaseDatasetLoader":
        """Build the loader from the experiment config."""
        ds = get_dataset_config(config, cls.dataset_name.value)
        return cls(
            raw_dir=ds["raw_dir"],
            processed_dir=ds["processed_dir"],
            seed=config["random_seed"],
            split=ds.get("split"),
            sample_size=ds.get("sample_size"),
        )

    @property
    def source_info(self) -> dict[str, str]:
        return DATASET_SOURCES[self.dataset_name.value]

    def is_available(self) -> bool:
        """True if the raw directory contains any data files (ignores .gitkeep)."""
        if not self.raw_dir.exists():
            return False
        return any(
            p.is_file() and not p.name.startswith(".") for p in self.raw_dir.rglob("*")
        )

    def check_available(self) -> None:
        """Raise a helpful error if the raw data is missing. Never downloads."""
        if not self.is_available():
            raise DatasetNotAvailableError(
                f"No raw data found for '{self.dataset_name.value}' in {self.raw_dir}.\n"
                f"Download it manually from: {self.source_info['homepage']}\n"
                f"Notes: {self.source_info['notes']}"
            )

    @abstractmethod
    def load_raw(self) -> Any:
        """Read the raw files from ``self.raw_dir`` without modifying them."""

    @abstractmethod
    def to_records(self, raw: Any) -> list[DatasetRecord]:
        """Convert raw data into validated, task-specific records."""

    def load(self, sample_size: int | None = None) -> list[DatasetRecord]:
        """Load, convert and reproducibly sample records.

        ``sample_size`` overrides the configured value; None means use config.
        """
        self.check_available()
        records = self.to_records(self.load_raw())
        n = sample_size if sample_size is not None else self.sample_size
        sampled = deterministic_sample(records, n, self.seed)
        logger.info(
            "Loaded %d/%d %s records (seed=%d)",
            len(sampled), len(records), self.dataset_name.value, self.seed,
        )
        return sampled


# ---------------------------------------------------------------------------
# Dataset-specific loaders (PLACEHOLDERS)
# ---------------------------------------------------------------------------
class QasperLoader(BaseDatasetLoader):
    """QASPER: question answering + evidence selection over NLP papers.

    Reads the raw Hugging Face snapshot saved by
    ``python -m src.data.qasper_pipeline download`` (``data/raw/qasper/hf_snapshot/``).
    One QasperRecord is produced per (paper, question), with every annotator's
    answer and the paper's full text attached. See ``src/data/qasper_preprocessing.py``
    for the conversion rules.
    """

    dataset_name = DatasetName.QASPER

    def load_raw(self) -> Any:
        from src.data.qasper_loader import load_raw_snapshot, snapshot_dir

        if not snapshot_dir(self.raw_dir).exists():
            raise DatasetNotAvailableError(
                f"No QASPER snapshot in {snapshot_dir(self.raw_dir)}. "
                "Download it manually with: python -m src.data.qasper_pipeline download"
            )
        return load_raw_snapshot(self.raw_dir)

    def to_records(self, raw: Any) -> list[QasperRecord]:
        """Convert the configured split (or all splits if ``split`` is None)."""
        from src.data.qasper_preprocessing import attach_full_text, convert_split

        splits = [self.split] if self.split else list(raw)
        unknown = [s for s in splits if s not in raw]
        if unknown:
            raise ValueError(f"Unknown QASPER split(s) {unknown}; available: {list(raw)}")
        records: list[QasperRecord] = []
        for split in splits:
            papers, split_records, _report = convert_split(iter(raw[split]), split)
            records.extend(attach_full_text(split_records, papers))
        return records


class SummEvalLoader(BaseDatasetLoader):
    """SummEval: system summaries of CNN/DailyMail articles with human ratings.

    Expected raw file, e.g.:
        data/raw/summeval/model_annotations.aligned.paired.jsonl
    One SummEvalRecord is produced per (document, system) pair, with expert
    scores for coherence, consistency, fluency and relevance.
    """

    dataset_name = DatasetName.SUMMEVAL

    def load_raw(self) -> Any:
        # PLACEHOLDER: implement in notebook 02.
        raise NotImplementedError("SummEval raw loading not implemented yet (notebook 02).")

    def to_records(self, raw: Any) -> list[SummEvalRecord]:
        # PLACEHOLDER: decide how to aggregate expert annotations (e.g. mean of 3 experts).
        raise NotImplementedError("SummEval record conversion not implemented yet (notebook 02).")


class RAGTruthLoader(BaseDatasetLoader):
    """RAGTruth: RAG responses with span-level hallucination annotations.

    Expected raw files:
        data/raw/ragtruth/source_info.jsonl
        data/raw/ragtruth/response.jsonl
    Responses are joined with their source (prompt/context) on ``source_id``.
    """

    dataset_name = DatasetName.RAGTRUTH

    def load_raw(self) -> Any:
        # PLACEHOLDER: implement in notebook 03.
        raise NotImplementedError("RAGTruth raw loading not implemented yet (notebook 03).")

    def to_records(self, raw: Any) -> list[RAGTruthRecord]:
        # PLACEHOLDER: join on source_id and map labels -> HallucinationSpan.
        raise NotImplementedError("RAGTruth record conversion not implemented yet (notebook 03).")


LOADERS: dict[str, type[BaseDatasetLoader]] = {
    DatasetName.QASPER.value: QasperLoader,
    DatasetName.SUMMEVAL.value: SummEvalLoader,
    DatasetName.RAGTRUTH.value: RAGTruthLoader,
}


def get_loader(dataset_name: str, config: dict[str, Any]) -> BaseDatasetLoader:
    """Return the configured loader for ``dataset_name``."""
    try:
        loader_cls = LOADERS[dataset_name]
    except KeyError:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Options: {sorted(LOADERS)}") from None
    return loader_cls.from_config(config)
