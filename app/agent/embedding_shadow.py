"""Local embeddings for observation only. Produces scores, never authorization."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from app.agent.semantic import _PROTOTYPES


class EmbeddingShadow:
    def __init__(self, encode: Callable, *, model_id: str, fingerprint: str | None = None,
                 prototypes: tuple = tuple(_PROTOTYPES.items())):
        self._encode = encode
        self.model_id = model_id
        self.fingerprint = fingerprint
        pairs = [(label, text) for label, examples in prototypes for text in examples]
        self._labels = [label for label, _ in pairs]
        self._prototypes = self._vectors([text for _, text in pairs])
        if len({len(vector) for vector in self._prototypes}) != 1:
            raise ValueError("Prototype embedding dimensions do not match")

    def _vectors(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        result = []
        for row in self._encode(texts):
            vector = tuple(float(x) for x in row)
            norm = math.hypot(*vector)
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError("Received a zero-length or nonfinite embedding")
            result.append(tuple(x / norm for x in vector))
        if len(result) != len(texts):
            raise ValueError("Encoder returned the wrong batch size")
        return result

    def score(self, text: str) -> dict:
        started = perf_counter()
        vector, = self._vectors([text])
        scores = dict.fromkeys(self._labels, -1.0)
        for label, prototype in zip(self._labels, self._prototypes, strict=True):
            similarity = sum(a * b for a, b in zip(vector, prototype, strict=True))
            scores[label] = max(scores[label], min(1.0, similarity))
        (label, best), (_, second) = sorted(scores.items(), key=lambda row: row[1], reverse=True)[:2]
        return {
            "model": self.model_id, "model_sha256": self.fingerprint, "status": "scored",
            "label": label, "score": best, "margin": best - second, "scores": scores,
            "latency_seconds": round(perf_counter() - started, 6),
        }


def _snapshot_hash(directory: Path) -> str:
    fingerprint = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file()
                   and not (set(path.relative_to(directory).parts) & {".cache", ".git"}))
    if not files:
        raise ValueError(f"Empty local model directory: {directory}")
    for path in files:
        with path.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").digest()
        fingerprint.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0" + file_hash)
    return fingerprint.hexdigest()


@lru_cache(maxsize=2)
def load_embedding_shadow(model_dir: str, *, prototypes: tuple = tuple(_PROTOTYPES.items())) -> EmbeddingShadow:
    directory = Path(model_dir).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"Local model directory does not exist: {directory}")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install requirements-embeddings.txt to run the embedding backend") from exc
    fingerprint = _snapshot_hash(directory)
    model = SentenceTransformer(str(directory), device="cpu", local_files_only=True, trust_remote_code=False)

    def encode(texts):
        return model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)

    return EmbeddingShadow(encode, model_id=directory.name, fingerprint=fingerprint, prototypes=prototypes)
