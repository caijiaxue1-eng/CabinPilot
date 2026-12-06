"""Small offline intent classifier, used only to propose confirmable actions.

Character n-gram TF-IDF prototypes are a dependency-free local classifier.
The score is cosine similarity, not a calibrated probability. The independent
other class and the winning margin let the classifier abstain.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache


_PROTOTYPES = {
    "cooler": ("车内闷热得难受", "热得浑身冒汗", "座舱里热烘烘的", "身上都热出汗了"),
    "warmer": ("车内冷冰冰的", "冷得手指都没感觉了", "车厢里凉飕飕的", "冻得直打哆嗦"),
    "fresh_air": ("这里空气不新鲜", "车里空气不流通很闷", "车厢空气太憋闷了", "车里的空气好浑浊"),
    "defog": ("挡风玻璃雾蒙蒙的", "前挡玻璃有雾气", "前窗玻璃上蒙了一层雾", "挡风玻璃上起了一大片水雾"),
    "less_fan": ("出风太强了吹得难受", "风扇吹得太猛烈了", "车内的风太猛了", "出风口吹得我不舒服"),
    "other": ("请升起后面的车窗", "查查今天的天气", "把空调设到二十五度", "介绍一下风扇工作原理",
              "玻璃已经擦干净了", "外面的天气很冷", "我只是说外面起了雾", "谢谢你的帮助",
              "车里有奇怪的声音", "解释一下什么叫寒冷", "我喜欢现在的设置", "导航去图书馆",
              "希望窗户保持关闭", "这样的风量挺舒服", "不要做任何调整"),
}
MIN_SCORE = 0.48
MIN_MARGIN = 0.15
# Calibrated on the 60 prob_calibration rows in evaluation/calibration/semantic.tsv.
TFIDF_TEMPERATURE = 0.10539922456186433
BGE_TEMPERATURE = 0.035084354100845025


def _features(text: str) -> Counter:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(re.findall(r"[\u4e00-\u9fff\w]", text))
    return Counter(text[i:i+n] for n in (1, 2, 3) for i in range(len(text) - n + 1))


def _vector(features: Counter, idf: dict) -> dict:
    weighted = {word: (1 + math.log(count)) * idf[word] for word, count in features.items() if word in idf}
    length = math.sqrt(sum(value ** 2 for value in weighted.values()))
    return {word: value / length for word, value in weighted.items()} if length else {}


@lru_cache(maxsize=4)
def _fit(prototypes: tuple = tuple(_PROTOTYPES.items())):
    documents = [(label, _features(text)) for label, examples in prototypes for text in examples]
    frequencies = Counter(word for _, features in documents for word in features)
    idf = {word: 1 + math.log((1 + len(documents)) / (1 + count)) for word, count in frequencies.items()}
    return idf, [(label, _vector(features, idf)) for label, features in documents]


@dataclass(frozen=True)
class SemanticCandidate:
    label: str
    score: float
    margin: float
    accepted: bool

    def as_dict(self):
        return asdict(self)


def diagnose(text: str, *, prototypes: tuple | None = None) -> dict:
    """Expose all raw class scores for evaluation, without altering the deployed gate."""
    idf, examples = _fit() if prototypes is None else _fit(prototypes)
    features = _features(text)
    query = _vector(features, idf)
    scores = dict.fromkeys((label for label, _ in examples), 0.0)
    for label, example in examples:
        score = sum(value * example.get(word, 0) for word, value in query.items())
        scores[label] = max(scores[label], score)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    label, score = ranked[0]
    margin = score - ranked[1][1]
    enough_evidence = (
        len(query) >= 4 and sum(len(word) >= 2 for word in query) >= 2
        and len(query) / max(1, len(features)) >= 0.30
    )
    cabin_statement = not re.search(r"车外|室外|外面|天气预报|如果|假如|解释|翻译|怎么|不要|帮我|请(?:把|开|关|调|查)", text)
    accepted = (enough_evidence and cabin_statement and label != "other"
                and score >= MIN_SCORE and margin >= MIN_MARGIN)
    return {
        "prediction": SemanticCandidate(label, round(score, 6), round(margin, 6), accepted),
        "scores": scores,
        "evidence_ok": enough_evidence,
        "statement_ok": cabin_statement,
    }


def classify(text: str) -> SemanticCandidate:
    return diagnose(text)["prediction"]


def score_distribution(scores: dict[str, float], temperature: float) -> dict[str, float]:
    peak = max(scores.values())
    scaled = {label: math.exp((score - peak) / temperature) for label, score in scores.items()}
    total = sum(scaled.values())
    return {label: score / total for label, score in scaled.items()}


def fuse_scores(tfidf: dict[str, float], bge: dict[str, float]) -> dict[str, float]:
    """Rank the same six intents by an equal blend of calibrated scores."""
    if tfidf.keys() != _PROTOTYPES.keys() or bge.keys() != _PROTOTYPES.keys():
        raise ValueError("Fusion requires both scores for each CabinPilot intent")
    lexical = score_distribution(tfidf, TFIDF_TEMPERATURE)
    semantic = score_distribution(bge, BGE_TEMPERATURE)
    return {label: (lexical[label] + semantic[label]) / 2 for label in _PROTOTYPES}
