"""Read previously saved benchmark reports after dataset and report renames."""
from __future__ import annotations

REFERENCE_PATH_ALIASES = {
    "evaluation/phase2/semantic.tsv": "evaluation/calibration/semantic.tsv",
    "evaluation/phase5/semantic.tsv": "evaluation/embedding/semantic.tsv",
    "evaluation/phase6/phase5_other.tsv": "evaluation/intent/non_comfort_subtypes.tsv",
    "evaluation/phase6/semantic.tsv": "evaluation/intent/semantic.tsv",
    "evaluation/phase6/compounds.json": "evaluation/intent/compounds.json",
}
RETRIEVAL_EXPERIMENTS = {"retrieval_shadow_only", "phase7_shadow_only"}
RAW_VARIANTS = {"raw_baseline", "phase6_baseline"}


def reference_hashes_match(recorded, expected) -> bool:
    if not isinstance(recorded, dict) or len(recorded) != len(expected):
        return False
    normalized = {REFERENCE_PATH_ALIASES.get(path, path): digest for path, digest in recorded.items()}
    return normalized == expected


def retrieval_metadata_matches(report, reference_hashes, challenge_hash) -> bool:
    return (
        report.get("experiment") in RETRIEVAL_EXPERIMENTS
        and report.get("mode") == "local_scoring"
        and reference_hashes_match(
            report.get("reference_dataset_sha256", report.get("phase6_dataset_sha256")), reference_hashes
        )
        and report.get("challenge_sha256", report.get("phase7_challenge_sha256")) == challenge_hash
        and bool(report.get("embedding"))
    )
