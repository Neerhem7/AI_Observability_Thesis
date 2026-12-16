"""SummEval raw-data access: explicit download, integrity checks, read-only loading.

Source (authoritative)
----------------------
SummEval (Fabbri et al., 2021, TACL; https://github.com/Yale-LILY/SummEval, MIT
licence). The README section "Human annotations" links the annotation file
``model_annotations.aligned.jsonl``, hosted on Google Cloud Storage. It holds
summaries by 16 systems for 100 CNN/DailyMail test articles (1,600 lines). Each
summary has 3 expert and 5 crowd ("turker") annotations on four dimensions, and
each article has 11 reference summaries.

The annotation file contains **no article text**. The README says to pair it
with the original CNN/DailyMail story files from the DMQA page
(https://cs.nyu.edu/~kcho/DMQA/) using ``data_processing/pair_data.py``. This
module downloads those official story archives, but keeps only the story files
the annotations reference (byte-for-byte copies of the archive members). The
pairing itself (``parse_story_file``) copies the official script's logic.

Raw-data policy
---------------
* Only ``download_summeval`` touches the network, and only when it is called
  explicitly (CLI ``download``).
* Raw files live in ``data/raw/summeval/`` and are never modified or
  overwritten. An existing file whose hash does not match the manifest raises
  ``SummEvalIntegrityError`` instead of being replaced.
* Re-running the download skips files that are already present and verified.
* ``DOWNLOAD_MANIFEST.json`` records the source, URLs, retrieval dates, sizes
  and SHA-256 of every raw file and of each story archive streamed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import tarfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

from src.config import get_dataset_config

logger = logging.getLogger(__name__)

ANNOTATIONS_FILENAME = "model_annotations.aligned.jsonl"
MANIFEST_FILENAME = "DOWNLOAD_MANIFEST.json"
STORIES_PREFIX = "cnndm"  # raw "filepath" values start with "cnndm/<source>/stories/"
DEFAULT_DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")
RAW_REQUIRED_FIELDS = (
    "id", "model_id", "decoded", "filepath",
    "expert_annotations", "turker_annotations", "references",
)
LICENSE_NOTE = (
    "SummEval code and annotations: MIT licence (Yale-LILY/SummEval). The README asks "
    "users to cite Fabbri et al. (2021) and, when using model outputs, the original "
    "system papers. Source articles: CNN/DailyMail stories (Hermann et al., 2015; "
    "DMQA, NYU), for research use; cite Hermann et al. (2015)."
)
CITATION = (
    "Fabbri, A. R., Kryściński, W., McCann, B., Xiong, C., Socher, R., & Radev, D. (2021). "
    "SummEval: Re-evaluating Summarization Evaluation. TACL 9, 391-409. arXiv:2007.12626"
)
USER_AGENT = "summeval-dataset-downloader/1.0 (research use)"

# System ids present in the annotations -> (title, type) from the official README table.
SYSTEM_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "M0": {"name": "Lead-3 Baseline", "type": "extractive"},
    "M1": {"name": "Neural Document Summarization by Jointly Learning to Score and Select Sentences", "type": "extractive"},
    "M2": {"name": "BANDITSUM: Extractive Summarization as a Contextual Bandit", "type": "extractive"},
    "M5": {"name": "Learning to Extract Coherent Summary via Deep Reinforcement Learning", "type": "extractive"},
    "M8": {"name": "Get To The Point: Summarization with Pointer-Generator Networks", "type": "abstractive"},
    "M9": {"name": "Fast Abstractive Summarization with Reinforce-Selected Sentence Rewriting", "type": "abstractive"},
    "M10": {"name": "Bottom-Up Abstractive Summarization", "type": "abstractive"},
    "M11": {"name": "Improving Abstraction in Text Summarization", "type": "abstractive"},
    "M12": {"name": "A Unified Model for Extractive and Abstractive Summarization using Inconsistency Loss", "type": "abstractive"},
    "M13": {"name": "Multi-Reward Reinforced Summarization with Saliency and Entailment", "type": "abstractive"},
    "M14": {"name": "Soft Layer-Specific Multi-Task Summarization with Entailment and Question Generation", "type": "abstractive"},
    "M15": {"name": "Closed-Book Training to Improve Summarization Encoder Memory", "type": "abstractive"},
    "M17": {"name": "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)", "type": "abstractive"},
    "M20": {"name": "Fine-Tuning GPT-2 from Human Preferences", "type": "abstractive"},
    "M22": {"name": "BART: Denoising Sequence-to-Sequence Pre-training", "type": "abstractive"},
    "M23": {"name": "PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization", "type": "abstractive"},
}


class SummEvalDownloadError(RuntimeError):
    """A download failed or returned something other than the expected file."""


class SummEvalIntegrityError(RuntimeError):
    """Raw files are missing, altered, or would be overwritten."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def summeval_settings(config: dict[str, Any]) -> dict[str, Any]:
    ds = get_dataset_config(config, "summeval")
    scale = ds.get("rating_scale") or {}
    groups = ds.get("annotator_groups") or {}
    return {
        "raw_dir": Path(ds["raw_dir"]),
        "processed_dir": Path(ds["processed_dir"]),
        "source_repo": ds.get("source_repo"),
        "source_repo_commit": ds.get("source_repo_commit"),
        "annotations_url": ds.get("annotations_url"),
        "annotations_md5_base64": ds.get("annotations_md5_base64"),
        "story_archives": dict(ds.get("story_archives") or {}),
        "dimensions": tuple(ds.get("dimensions") or DEFAULT_DIMENSIONS),
        "rating_min": int(scale.get("min", 1)),
        "rating_max": int(scale.get("max", 5)),
        "expected_annotators": {"expert": int(groups.get("expert", 3)), "crowd": int(groups.get("crowd", 5))},
    }


# ---------------------------------------------------------------------------
# Hashing / IO helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_base64_file(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - only to compare with the hash GCS publishes
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode("ascii")


def open_url(url: str, timeout: float = 120.0) -> BinaryIO:
    """Open a URL for streaming (binary). Network errors become SummEvalDownloadError."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - fixed https URLs from config
    except urllib.error.HTTPError as exc:
        raise SummEvalDownloadError(f"HTTP {exc.code} while downloading {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SummEvalDownloadError(f"Could not download {url}: {exc}") from exc


class _HashingReader(io.RawIOBase):
    """Wrap a stream; hash and count every byte read (for streamed archives)."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.sha256 = hashlib.sha256()
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        data = self._stream.read(len(b))
        n = len(data)
        b[:n] = data
        self.sha256.update(data)
        self.size += n
        return n

    def drain(self) -> None:
        for chunk in iter(lambda: self.read(1 << 20), b""):
            pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_new_file(path: Path, data: bytes) -> None:
    """Create ``path`` atomically; refuse to overwrite an existing file."""
    if path.exists():
        raise SummEvalIntegrityError(f"Refusing to overwrite existing raw file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def manifest_path(raw_dir: Path) -> Path:
    return Path(raw_dir) / MANIFEST_FILENAME


def read_manifest(raw_dir: Path) -> dict[str, Any]:
    path = manifest_path(raw_dir)
    if not path.exists():
        raise SummEvalIntegrityError(
            f"No SummEval download manifest at {path}. Run: python -m src.data.summeval_pipeline download"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(raw_dir: Path, manifest: dict[str, Any]) -> None:
    path = manifest_path(raw_dir)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _story_member_name(filepath: str) -> str:
    """Raw filepath ``cnndm/cnn/stories/x.story`` -> archive member ``cnn/stories/x.story``."""
    parts = Path(filepath).parts
    if len(parts) < 4 or parts[0] != STORIES_PREFIX or parts[2] != "stories":
        raise SummEvalIntegrityError(f"Unexpected story filepath format: {filepath!r}")
    return "/".join(parts[1:])


def news_source_of(filepath: str) -> str:
    return Path(filepath).parts[1] if len(Path(filepath).parts) > 1 else "unknown"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _download_annotations(
    raw_dir: Path, s: dict[str, Any], manifest: dict[str, Any], fetch: Callable[[str], BinaryIO]
) -> None:
    path = raw_dir / ANNOTATIONS_FILENAME
    entry = manifest.get("files", {}).get(ANNOTATIONS_FILENAME)
    if path.exists():
        if entry and sha256_file(path) != entry["sha256"]:
            raise SummEvalIntegrityError(f"{path} does not match its manifest hash; not overwriting.")
        logger.info("Annotations already present (%s); skipping download.", path)
        if entry:
            return
        found_locally = True
    else:
        found_locally = False
        url = s["annotations_url"]
        if not url:
            raise SummEvalDownloadError("datasets.summeval.annotations_url is not configured")
        logger.info("Downloading SummEval annotations from %s", url)
        stream = fetch(url)
        try:
            data = stream.read()
        finally:
            stream.close()
        if not data or data.lstrip()[:1] != b"{":
            raise SummEvalDownloadError(
                f"Downloaded annotations from {url} do not look like JSONL (got {data[:60]!r})"
            )
        expected = s.get("annotations_md5_base64")
        got = base64.b64encode(hashlib.md5(data).digest()).decode("ascii")  # noqa: S324
        if expected and got != expected:
            raise SummEvalDownloadError(
                f"MD5 mismatch for {url}: expected {expected} (published by the host), got {got}"
            )
        _write_new_file(path, data)
    manifest.setdefault("files", {})[ANNOTATIONS_FILENAME] = {
        "url": s["annotations_url"],
        "retrieved_at": None if found_locally else _now(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "md5_base64": md5_base64_file(path),
        "md5_base64_expected": s.get("annotations_md5_base64"),
        "role": "official SummEval human annotations (unpaired; no article text)"
        + (" - found locally; retrieval date unknown" if found_locally else ""),
    }


def required_story_paths(raw_dir: Path) -> list[str]:
    """Distinct ``filepath`` values referenced by the annotation file (sorted)."""
    paths = set()
    for _, row, error in iter_annotation_lines(raw_dir):
        if error is None and isinstance(row.get("filepath"), str):
            paths.add(row["filepath"])
    return sorted(paths)


def _download_stories(
    raw_dir: Path, s: dict[str, Any], manifest: dict[str, Any], fetch: Callable[[str], BinaryIO]
) -> None:
    files = manifest.setdefault("files", {})
    needed = required_story_paths(raw_dir)
    by_source: dict[str, list[str]] = {}
    for fp in needed:
        target = raw_dir / fp
        entry = files.get(fp)
        if target.exists():
            if entry and sha256_file(target) != entry["sha256"]:
                raise SummEvalIntegrityError(f"{target} does not match its manifest hash; not overwriting.")
            if entry:
                continue
            files[fp] = {"sha256": sha256_file(target), "size_bytes": target.stat().st_size,
                         "role": "CNN/DailyMail story file (found locally; origin not recorded)"}
            continue
        by_source.setdefault(news_source_of(fp), []).append(fp)

    for source, paths in sorted(by_source.items()):
        url = s["story_archives"].get(source)
        if not url:
            raise SummEvalDownloadError(f"No story archive URL configured for news source {source!r}")
        wanted = {_story_member_name(fp): fp for fp in paths}
        logger.info("Streaming %s story archive for %d stories from %s", source, len(wanted), url)
        stream = fetch(url)
        reader = _HashingReader(stream)
        buffered = io.BufferedReader(reader, buffer_size=1 << 20)
        found: dict[str, bytes] = {}
        try:
            head = buffered.peek(2)[:2]
            if head != b"\x1f\x8b":
                raise SummEvalDownloadError(
                    f"{source} archive from {url} is not gzip (got {head!r}); the host may have "
                    "returned an HTML confirmation or error page."
                )
            with tarfile.open(fileobj=buffered, mode="r|gz") as tar:
                for member in tar:
                    name = member.name.lstrip("./")
                    if member.isfile() and name in wanted:
                        fh = tar.extractfile(member)
                        found[name] = fh.read() if fh else b""
            reader.drain()
        except tarfile.TarError as exc:
            raise SummEvalDownloadError(f"Could not read {source} story archive: {exc}") from exc
        finally:
            stream.close()
        missing = sorted(set(wanted) - set(found))
        if missing:
            raise SummEvalDownloadError(
                f"{len(missing)} referenced stories not found in the {source} archive, e.g. {missing[:3]}"
            )
        archive_info = {
            "url": url, "retrieved_at": _now(), "size_bytes": reader.size,
            "sha256": reader.sha256.hexdigest(), "stories_extracted": len(found),
            "note": "Streamed; only the story files referenced by the annotations are kept, "
            "byte-for-byte. The archive itself is not stored.",
        }
        manifest.setdefault("story_archives", {})[source] = archive_info
        for name, data in sorted(found.items()):
            fp = wanted[name]
            _write_new_file(raw_dir / fp, data)
            files[fp] = {
                "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
                "archive": source, "archive_member": name,
                "role": "CNN/DailyMail story file (verbatim archive member)",
            }


def download_summeval(
    raw_dir: Path, settings: dict[str, Any], fetch: Callable[[str], BinaryIO] | None = None
) -> dict[str, Any]:
    """Download the annotations and the referenced story files into ``raw_dir``.

    Idempotent: files already present and matching the manifest are skipped,
    so a re-run makes no network requests. Returns the manifest.
    """
    fetch = fetch or open_url
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest = read_manifest(raw_dir)
    except SummEvalIntegrityError:
        manifest = {
            "dataset": "SummEval",
            "source_repo": settings.get("source_repo"),
            "source_repo_commit_consulted": settings.get("source_repo_commit"),
            "created_at": _now(),
            "license": LICENSE_NOTE,
            "citation": CITATION,
            "pairing": "Article text is NOT stored here; preprocessing derives it from the story "
            "files with the logic of the official data_processing/pair_data.py.",
            "files": {},
        }
    _download_annotations(raw_dir, settings, manifest, fetch)
    _write_manifest(raw_dir, manifest)  # persist progress even if the stories step fails
    _download_stories(raw_dir, settings, manifest, fetch)
    manifest["last_verified_at"] = _now()
    _write_manifest(raw_dir, manifest)
    logger.info("SummEval raw data ready in %s (%d files)", raw_dir, len(manifest["files"]))
    return manifest


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------
def verify_raw_integrity(raw_dir: Path, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-hash every raw file listed in the manifest. Never modifies anything."""
    raw_dir = Path(raw_dir)
    manifest = read_manifest(raw_dir)
    missing, mismatched = [], []
    for rel, entry in manifest.get("files", {}).items():
        path = raw_dir / rel
        if not path.exists():
            missing.append(rel)
        elif sha256_file(path) != entry["sha256"]:
            mismatched.append(rel)
    ann = raw_dir / ANNOTATIONS_FILENAME
    expected_md5 = (settings or {}).get("annotations_md5_base64")
    md5_ok = None
    if expected_md5 and ann.exists():
        md5_ok = md5_base64_file(ann) == expected_md5
    stories_listed = sum(1 for rel in manifest.get("files", {}) if rel.startswith(STORIES_PREFIX + "/"))
    stories_needed = len(required_story_paths(raw_dir)) if ann.exists() else None
    return {
        "files_checked": len(manifest.get("files", {})),
        "missing": missing,
        "hash_mismatch": mismatched,
        "annotations_md5_matches_published": md5_ok,
        "story_files_in_manifest": stories_listed,
        "story_files_referenced": stories_needed,
        "ok": not missing and not mismatched and md5_ok is not False
        and (stories_needed is None or stories_listed >= stories_needed),
    }


# ---------------------------------------------------------------------------
# Read-only loading
# ---------------------------------------------------------------------------
def iter_annotation_lines(raw_dir: Path) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """Yield ``(line_number, row, error)`` for every non-empty line (1-based numbers)."""
    path = Path(raw_dir) / ANNOTATIONS_FILENAME
    if not path.exists():
        raise SummEvalIntegrityError(
            f"No SummEval annotations at {path}. Run: python -m src.data.summeval_pipeline download"
        )
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                yield i, None, f"invalid_json: {exc.msg}"
                continue
            if not isinstance(row, dict):
                yield i, None, "invalid_json: line is not a JSON object"
                continue
            yield i, row, None


def read_story(raw_dir: Path, filepath: str) -> str | None:
    """Raw story file content (UTF-8), or None when the file is absent."""
    path = Path(raw_dir) / filepath
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def parse_story_file(content: str) -> str:
    """Official pairing logic (SummEval ``data_processing/pair_data.py``), unchanged:
    drop everything from the first ``@highlight``, strip lines, drop empty
    ones, join with single spaces."""
    content_raw = content.split("@highlight")[0]
    return " ".join(filter(None, [x.strip() for x in content_raw.split("\n")]))


def story_highlights(content: str) -> list[str]:
    """The ``@highlight`` entries of a story (CNN/DM reference bullets), stripped."""
    parts = content.split("@highlight")[1:]
    return [" ".join(x.split()) for x in parts if x.strip()]
