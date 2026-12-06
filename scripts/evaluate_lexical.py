"""Compare the two lexical scorers and their contribution to BGE shortlists."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from app.agent.semantic import _features
from app.evaluation import intent_suite, retrieval_suite
from app.evaluation.metrics import class_metrics, distribution
from app.evaluation.embedding_evaluation import _csv
from app.evaluation.replay_compat import RAW_VARIANTS, retrieval_metadata_matches
from scripts.run_eval_research import write_json

K1 = 1.2
B = 0.75
TOP_K = 3
LEXICAL_BACKENDS = ("tfidf", "bm25")


class BM25:
    """Score each original prototype and keep the highest score per label."""

    def __init__(self):
        documents = [(label, _features(text)) for label, texts in intent_suite.PROTOTYPES for text in texts]
        sizes = [sum(terms.values()) for _, terms in documents]
        average_size = sum(sizes) / len(sizes)
        frequencies = Counter(term for _, terms in documents for term in terms)
        idf = {term: math.log1p((len(documents) - count + 0.5) / (count + 0.5))
               for term, count in frequencies.items()}
        self.prototypes = []
        for (label, terms), size in zip(documents, sizes, strict=True):
            length_factor = K1 * (1 - B + B * size / average_size)
            weights = {term: idf[term] * count * (K1 + 1) / (count + length_factor)
                       for term, count in terms.items()}
            self.prototypes.append((label, weights))

    def score(self, text):
        started = perf_counter()
        query_terms = _features(text)
        scores = dict.fromkeys(intent_suite.LABELS, 0.0)
        for label, weights in self.prototypes:
            score = sum(weights.get(term, 0.0) for term in query_terms)
            scores[label] = max(scores[label], score)
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        return {"label": first, "scores": scores, "margin": scores[first] - scores[second],
                "latency_seconds": perf_counter() - started}


def load_bge(path, examples, reference_hashes, challenge_hash):
    summary_bytes, csv_bytes = retrieval_suite._report_files(path)
    report = json.loads(summary_bytes)
    if not retrieval_metadata_matches(report, reference_hashes, challenge_hash):
        raise ValueError("Choose a local-scoring Retrieval report with BGE and the same datasets/prototypes")
    expected = {row.id: row.model_dump() for row in examples}
    archive_rows = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))
    scores_by_id = {}
    for row in archive_rows:
        if row["backend"] != "embedding" or row["variant"] not in RAW_VARIANTS:
            continue
        key = row["id"]
        if (key not in expected or key in scores_by_id
                or any(row[field] != value for field, value in expected[key].items())):
            raise ValueError(f"Retrieval BGE report sample mismatch or duplicate: {key}")
        scores = json.loads(row["scores"])
        distribution(scores, labels=intent_suite.LABELS)
        if sorted(intent_suite.LABELS, key=scores.get, reverse=True)[0] != row["prediction"]:
            raise ValueError(f"Retrieval BGE report label does not match its scores: {key}")
        scores_by_id[key] = scores
    if scores_by_id.keys() != expected.keys():
        raise ValueError("Retrieval BGE report is missing scores")
    return scores_by_id, report["embedding"]


def top_labels(scores, *, positive_only=False):
    ranked = sorted(intent_suite.LABELS, key=scores.get, reverse=True)
    return [label for label in ranked if not positive_only or scores[label] > 0][:TOP_K]


def combine_shortlist(bge, lexical):
    # Reserve two slots for BGE and the third for the highest new lexical match.
    fixed = bge[:TOP_K - 1]
    return fixed + [next((label for label in lexical if label not in fixed), bge[-1])]


def summarize_classification(rows):
    metrics = class_metrics(rows, labels=intent_suite.LABELS)
    covered = sum(row["label"] in row["top3"] for row in rows)
    return {
        **metrics, "top1_correct": sum(row["label"] == row["prediction"] for row in rows),
        "top3_hits": covered, "top3_recall": covered / len(rows),
    }


def summarize_fusion(rows):
    baseline = sum(row["label"] in row["bge_top3"] for row in rows)
    hits = sum(row["label"] in row["fused_top3"] for row in rows)
    covered_misses = sum(row["label"] not in row["bge_top3"] and row["label"] in row["top3"] for row in rows)
    rescued = sum(row["label"] not in row["bge_top3"] and row["label"] in row["fused_top3"] for row in rows)
    lost = sum(row["label"] in row["bge_top3"] and row["label"] not in row["fused_top3"] for row in rows)
    return {
        "samples": len(rows), "bge_top3_hits": baseline, "bge_top3_recall": baseline / len(rows),
        "bge_misses_found_in_lexical_top3": covered_misses,
        "fused_top3_hits": hits, "fused_top3_recall": hits / len(rows), "rescued": rescued, "lost": lost,
    }


def run(output, bge_report):
    legacy, fresh, hashes, challenge = retrieval_suite.load_data()
    examples = [*legacy, *fresh]
    bge, model = load_bge(bge_report, examples, hashes, challenge) if bge_report else (None, None)
    backends = {
        "tfidf": intent_suite._single_rows(examples, intent_suite._tfidf),
        "bm25": intent_suite._single_rows(examples, BM25().score),
    }
    budget, minimum = .05, 10
    calibrated, calibrated_rows, curves = retrieval_suite._evaluate_variants(backends, budget, minimum)
    decisions = {(r["backend"], r["id"]): r for r in calibrated_rows if r["variant"] == "combined"}
    rows = []
    for backend, source_rows in backends.items():
        for source in source_rows:
            decision = decisions[backend, source["id"]]
            top3 = top_labels(source["scores"], positive_only=True)
            bge_top3 = top_labels(bge[source["id"]]) if bge is not None else []
            rows.append({
                **source, "backend": backend, "cohort": decision["cohort"], "top3": top3, "bge_top3": bge_top3,
                "fused_top3": combine_shortlist(bge_top3, top3) if bge_top3 else [],
                "combined_prediction": decision["prediction"], "combined_gate_reason": decision["gate_reason"],
                "combined_confidence": decision["confidence"], "combined_gate_accepts": decision["calibration_gate_accepts"],
            })

    report = {
        "experiment": "cabinpilot_lexical_baseline_shadow",
        "reference_dataset_sha256": hashes, "challenge_sha256": challenge,
        "prototype_count": sum(len(texts) for _, texts in intent_suite.PROTOTYPES), "labels": intent_suite.LABELS,
        "tokenizer": "existing CabinPilot normalized character 1, 2 and 3 grams",
        "lexical_ranking": "max per-label prototype score; only positive lexical scores enter shortlist",
        "bm25": {"k1": K1, "b": B, "query_weight": "one per distinct feature"},
        "candidate_budget": TOP_K, "fusion": "BGE first two + highest new lexical candidate (else BGE third)",
        "embedding_replay": model, "risk_budget_calibration": budget, "min_accepted_calibration": minimum,
        "calibration_split_sizes": dict(Counter(e.split for e in examples if e.split != "test_candidate")),
        "tests": {}, "shadow_gate": {name: result["combined"] for name, result in calibrated.items()},
    }
    for cohort in ("all_test", "reference_set", "challenge_set"):
        report["tests"][cohort] = {}
        for name in LEXICAL_BACKENDS:
            group = [row for row in rows if row["backend"] == name and row["split"] == "test_candidate"
                     and (cohort == "all_test" or row["cohort"] == cohort)]
            metrics = {"lexical": summarize_classification(group)}
            if bge is not None:
                metrics["fusion"] = summarize_fusion(group)
            report["tests"][cohort][name] = metrics
            lexi = metrics["lexical"]
            print(f"{cohort:17} {name:5} Top-1 {lexi['top1_correct']}/{len(group)}, "
                  f"Top-3 {lexi['top3_hits']}/{len(group)}, Macro-F1 {lexi['macro_f1_supported_classes']:.3f}",
                  flush=True)
            if bge is not None:
                fusion = metrics["fusion"]
                print(f"  BGE+{name} Top-3 {fusion['fused_top3_hits']}/{len(group)} "
                      f"(BGE {fusion['bge_top3_hits']}/{len(group)}, +{fusion['rescued']}/-{fusion['lost']})")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", report)
    _csv(output / "predictions.csv", rows)
    _csv(output / "risk_coverage.csv", [row for row in curves if row["variant"] == "combined"])
    print(f"Report directory: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge-report", type=Path, help="Optional Retrieval local report ZIP or directory")
    parser.add_argument("--output-dir", type=Path, help="New directory for the output files")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    output = args.output_dir or retrieval_suite.ROOT / "evaluation_reports" / "lexical_baseline" / stamp
    run(output, args.bge_report)


if __name__ == "__main__":
    main()
