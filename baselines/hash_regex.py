# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Route with regex features and a trained signed feature-hashing model."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from ossp_router.heuristic import (
    episode_text,
    extract_features,
    write_submission_atomic,
)
from ossp_router.protocol import (
    MODEL_IDS,
    TIERS,
    Decision,
    Episode,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    load_bundled_policy,
    load_input,
    load_json,
    load_policy,
    parse_submission,
    policy_sha256,
    submission_to_dict,
)


ARTIFACT_TYPE = "ossp-hash-regex-linear-v1"
FEATURE_VERSION = 2
DEFAULT_HASH_BINS = 256
MIN_HASH_BINS = 16
MAX_HASH_BINS = 16_384
_FNV_OFFSET = 14_695_981_039_346_656_037
_FNV_PRIME = 1_099_511_628_211
_UINT64_MASK = (1 << 64) - 1
_TOKEN = re.compile(r"[A-Za-z]+|[가-힣]+|\d+|[^\w\s]", re.UNICODE)
_FORMAL_REASONING = re.compile(
    r"\b(?:prove|derive|theorem|lemma|counterexample|induction|"
    r"증명|유도|정리|보조정리|반례|귀납)\b",
    re.IGNORECASE,
)
_PROGRAM_ANALYSIS = re.compile(
    r"```|\b(?:traceback|exception|complexity|big[- ]?o|"
    r"시간\s*복잡도|공간\s*복잡도|예외|스택\s*추적)\b",
    re.IGNORECASE,
)
_MULTI_CONSTRAINT = re.compile(
    r"\b(?:exactly|at least|at most|must|only|without|"
    r"정확히|이상|이하|반드시|오직|제외하고)\b",
    re.IGNORECASE,
)
_SIMPLE_TRANSFORM = re.compile(
    r"\b(?:summari[sz]e|rewrite|translate|list|extract|"
    r"요약|바꾸|번역|나열|추출)\b",
    re.IGNORECASE,
)
# 한국어는 조사·어미가 붙어 단어 경계(\b)가 생기지 않으므로 경계 없이 찾습니다.
_QUANTIFIER = re.compile(
    r"\b(?:all|some|every|any|none|each|both|neither)\b|모든|어떤|아무|전부|각각",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|nothing|without)\b|않|아닌|아니|없",
    re.IGNORECASE,
)
_COUNTERFACTUAL = re.compile(
    r"\b(?:if|suppose|assuming|otherwise)\b|만약|였다면|라면|한다면",
    re.IGNORECASE,
)
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_NUM_UNIT = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg|kg|km|cm|mm|ms|GHz|MHz|kHz|GB|MB|KB)\b",
    re.IGNORECASE,
)

# --- 데이터셋 유형 (prompt 문자열만 사용) -----------------------------------
# label_source/type_scores/type_vector는 인자가 prompt 문자열뿐입니다.
# episode_id, split, 출처 메타데이터를 인자로 추가하지 마십시오. 규정상 모델
# 선택에 쓸 수 없는 값이며, 시그니처를 좁혀 위반을 구조적으로 막습니다.
TYPES = (
    "babilong",
    "cruxeval",
    "belebele-ko",
    "ruletaker",
    "truthfulqa",
    "hrmcr",
    "gsm8k",
    "deepmind-math",
    "aime",
    "unknown",
)
UPGRADE_MODEL_IDS = ("ax31", "axk1-think")
_KOREAN = re.compile(r"[가-힣]")
_OPTION = re.compile(r"^[A-D]\.\s", re.M)
_ASCII_WORD = re.compile(r"[A-Za-z]{2,}")


def _has_question(prompt: str) -> bool:
    return prompt.startswith("Question:") or "\nQuestion:" in prompt


def label_source(prompt: str) -> str:
    """학습 라벨 생성 전용 하드 라벨. 추론 경로에서는 type_vector를 씁니다."""

    if len(prompt) > 3_000:
        return "babilong"
    if "assert " in prompt and "def f(" in prompt:
        return "cruxeval"
    options = _OPTION.findall(prompt)
    korean = bool(_KOREAN.search(prompt))
    if _has_question(prompt):
        if not options:
            return "ruletaker"
        if korean:
            return "belebele-ko"
        if len(options) <= 2:
            return "truthfulqa"
        return "unknown"
    if korean:
        return "hrmcr"
    if len(_ASCII_WORD.findall(prompt)) >= 20:
        return "gsm8k"
    return "deepmind-math"


def _ramp(value: float, low: float, high: float) -> float:
    """low 이하 0, high 이상 1, 사이는 선형."""

    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return (value - low) / (high - low)


def type_scores(prompt: str) -> Mapping[str, float]:
    """유형별 신호 일치 점수. 하드 경계 대신 완만한 램프를 씁니다."""

    scores = {type_id: 0.0 for type_id in TYPES}
    korean = bool(_KOREAN.search(prompt))
    options = len(_OPTION.findall(prompt))
    has_question = _has_question(prompt)
    scores["babilong"] += 3.0 * _ramp(len(prompt), 1_500, 4_000)
    scores["cruxeval"] += (
        1.5 * ("assert " in prompt)
        + 1.5 * ("def f(" in prompt)
        + 0.5 * ("==" in prompt)
    )
    if has_question:
        scores["ruletaker"] += 2.0 * (options == 0)
        scores["belebele-ko"] += 1.5 * (options >= 3) + 1.5 * korean
        scores["truthfulqa"] += 1.5 * (options == 2) + 1.0 * (not korean)
    scores["hrmcr"] += 2.0 * (korean and not has_question)
    if not korean and not has_question:
        narrative = _ramp(len(_ASCII_WORD.findall(prompt)), 12, 28)
        scores["gsm8k"] += 2.5 * narrative
        scores["deepmind-math"] += 2.5 * (1.0 - narrative)
    # AIME는 프롬프트만으로 구별할 신호가 없어 deepmind-math로 흡수됩니다.
    return scores


def type_vector(prompt: str, temperature: float = 0.6) -> Tuple[float, ...]:
    """길이 10, 합 1.0의 soft 확률 벡터. 절대 원-핫을 반환하지 않습니다."""

    scores = type_scores(prompt)
    raw = [scores[type_id] for type_id in TYPES]
    strongest = max(raw)
    # 어떤 유형도 충분히 켜지지 않으면 unknown에 질량을 준다.
    raw[TYPES.index("unknown")] = max(0.0, 1.2 - strongest)
    shift = max(raw)
    weights = [math.exp((value - shift) / temperature) for value in raw]
    total = math.fsum(weights)
    return tuple(value / total for value in weights)


DENSE_FEATURE_NAMES = (
    "log_character_count",
    "log_word_count",
    "log_sentence_count",
    "log_message_count",
    "hangul_ratio",
    "log_code_marker_count",
    "log_math_marker_count",
    "numeric_density",
    "long_context",
    "log_reasoning_marker_count",
    "formal_reasoning",
    "program_analysis",
    "log_multi_constraint_count",
    "simple_transform",
    # 난이도 축 신호. 0~2 눈금으로 뭉뚱그리지 않고 원본 개수를 그대로 씁니다.
    "log_quantifier_count",
    "log_negation_count",
    "log_counterfactual_count",
    "log_acronym_count",
    "log_num_unit_count",
    # 유형 soft 확률. 순서는 TYPES와 같아야 합니다.
    *(f"type_{type_id}" for type_id in TYPES),
    # 상호작용. 승급 비용 배수가 유형·길이에 따라 크게 달라 곱이 필요합니다.
    "logic_x_log_length",
    *(f"type_{type_id}_x_log_length" for type_id in TYPES),
)


@dataclass(frozen=True)
class LinearHead:
    intercept: float
    coefficients: Tuple[float, ...]


@dataclass(frozen=True)
class HashRegexArtifact:
    hash_bins: int
    feature_mean: Tuple[float, ...]
    feature_scale: Tuple[float, ...]
    score_heads: Mapping[str, LinearHead]
    log_cost_heads: Mapping[str, LinearHead]
    global_margins: Mapping[str, float]
    type_safety_coefficients: Mapping[str, Mapping[str, float]]
    policy_id: str
    policy_digest: str
    training_summary: Mapping[str, Any]


@dataclass(frozen=True)
class HashRegexPlan:
    submission: Submission
    predicted_budget_ratio: float
    global_margin: float


def _stable_hash(value: str) -> int:
    digest = _FNV_OFFSET
    for byte in value.encode("utf-8"):
        digest ^= byte
        digest = (digest * _FNV_PRIME) & _UINT64_MASK
    return digest


def _normalized_tokens(text: str) -> Tuple[str, ...]:
    result = []
    for token in _TOKEN.findall(text):
        normalized = token.casefold()
        if normalized.isdecimal():
            normalized = "<number>"
        result.append(normalized)
    return tuple(result)


def raw_feature_vector(episode: Episode, hash_bins: int) -> Tuple[float, ...]:
    """Build dense regex features plus signed word unigram/bigram bins."""

    if (
        isinstance(hash_bins, bool)
        or not isinstance(hash_bins, int)
        or not MIN_HASH_BINS <= hash_bins <= MAX_HASH_BINS
        or hash_bins & (hash_bins - 1)
    ):
        raise ValueError("hash_bins는 허용 범위의 2의 거듭제곱이어야 합니다.")
    features = extract_features(episode)
    text = episode_text(episode)
    dense = (
        math.log1p(features.character_count),
        math.log1p(features.word_count),
        math.log1p(features.sentence_count),
        math.log1p(features.message_count),
        features.hangul_ratio,
        math.log1p(features.code_marker_count),
        math.log1p(features.math_marker_count),
        features.numeric_density,
        float(features.long_context),
        math.log1p(features.reasoning_marker_count),
        float(bool(_FORMAL_REASONING.search(text))),
        float(bool(_PROGRAM_ANALYSIS.search(text))),
        math.log1p(len(_MULTI_CONSTRAINT.findall(text))),
        float(bool(_SIMPLE_TRANSFORM.search(text))),
    )
    # 순서는 DENSE_FEATURE_NAMES와 정확히 같아야 합니다.
    quantifiers = len(_QUANTIFIER.findall(text))
    negations = len(_NEGATION.findall(text))
    types = type_vector(text)
    log_length = math.log1p(len(text))
    extra = (
        math.log1p(quantifiers),
        math.log1p(negations),
        math.log1p(len(_COUNTERFACTUAL.findall(text))),
        math.log1p(len(_ACRONYM.findall(text))),
        math.log1p(len(_NUM_UNIT.findall(text))),
        *types,
        math.log1p(quantifiers + negations) * log_length,
        *(probability * log_length for probability in types),
    )
    bins = [0.0] * hash_bins
    tokens = _normalized_tokens(text)
    hashed_features = [f"w1:{token}" for token in tokens]
    hashed_features.extend(
        f"w2:{left}\x1f{right}" for left, right in zip(tokens, tokens[1:])
    )
    for value in hashed_features:
        digest = _stable_hash(value)
        index = digest & (hash_bins - 1)
        bins[index] += -1.0 if digest & (1 << 63) else 1.0
    norm = math.sqrt(sum(value * value for value in bins))
    if norm:
        bins = [value / norm for value in bins]
    return dense + extra + tuple(bins)


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{label}은(는) JSON 객체여야 합니다.")
    return value


def _exact_keys(value: Mapping[str, Any], expected: Sequence[str], label: str) -> None:
    missing = sorted(set(expected) - set(value))
    extra = sorted(set(value) - set(expected))
    if missing or extra:
        raise ProtocolError(f"{label} 필드 오류: 누락={missing}, 초과={extra}")


def _integer(value: Any, label: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise ProtocolError(f"{label} 값이 허용 범위를 벗어났습니다.")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    return result


def _vector(value: Any, length: int, label: str) -> Tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ProtocolError(f"{label}은(는) 길이 {length}의 배열이어야 합니다.")
    return tuple(_number(item, f"{label}[{index}]") for index, item in enumerate(value))


def _head(value: Any, length: int, label: str) -> LinearHead:
    raw = _object(value, label)
    _exact_keys(raw, ("intercept", "coefficients"), label)
    return LinearHead(
        intercept=_number(raw["intercept"], f"{label}.intercept"),
        coefficients=_vector(
            raw["coefficients"], length, f"{label}.coefficients"
        ),
    )


def parse_artifact(value: Any) -> HashRegexArtifact:
    root = _object(value, "artifact")
    expected = (
        "artifact_type",
        "schema_version",
        "feature_version",
        "hash_algorithm",
        "hash_bins",
        "dense_feature_names",
        "model_ids",
        "policy_id",
        "policy_sha256",
        "feature_mean",
        "feature_scale",
        "score_heads",
        "log_cost_heads",
        "global_margins",
        "type_safety_coefficients",
        "training_summary",
    )
    _exact_keys(root, expected, "artifact")
    if root["artifact_type"] != ARTIFACT_TYPE:
        raise ProtocolError("지원하지 않는 hash-regex artifact_type입니다.")
    if (
        _integer(root["schema_version"], "artifact.schema_version", 1, 1) != 1
        or _integer(
            root["feature_version"],
            "artifact.feature_version",
            FEATURE_VERSION,
            FEATURE_VERSION,
        )
        != FEATURE_VERSION
    ):
        raise ProtocolError("지원하지 않는 hash-regex artifact 버전입니다.")
    if root["hash_algorithm"] != "fnv1a64-signed-word-1-2":
        raise ProtocolError("지원하지 않는 feature hash 방식입니다.")
    hash_bins = _integer(
        root["hash_bins"], "artifact.hash_bins", MIN_HASH_BINS, MAX_HASH_BINS
    )
    if hash_bins & (hash_bins - 1):
        raise ProtocolError("artifact.hash_bins는 2의 거듭제곱이어야 합니다.")
    if root["dense_feature_names"] != list(DENSE_FEATURE_NAMES):
        raise ProtocolError("dense feature 정의가 현재 런타임과 다릅니다.")
    if root["model_ids"] != list(MODEL_IDS):
        raise ProtocolError("artifact.model_ids가 공개 정책 모델과 다릅니다.")
    length = len(DENSE_FEATURE_NAMES) + hash_bins
    mean = _vector(root["feature_mean"], length, "artifact.feature_mean")
    scale = _vector(root["feature_scale"], length, "artifact.feature_scale")
    if any(item <= 0 for item in scale):
        raise ProtocolError("artifact.feature_scale은 모두 0보다 커야 합니다.")
    score_raw = _object(root["score_heads"], "artifact.score_heads")
    cost_raw = _object(root["log_cost_heads"], "artifact.log_cost_heads")
    if set(score_raw) != set(MODEL_IDS) or set(cost_raw) != set(MODEL_IDS):
        raise ProtocolError("artifact 선형 head의 모델 집합이 올바르지 않습니다.")
    margin_raw = _object(root["global_margins"], "artifact.global_margins")
    if set(margin_raw) != set(TIERS):
        raise ProtocolError("artifact 등급별 마진이 완전하지 않습니다.")
    margins = {
        tier: _number(margin_raw[tier], f"artifact.global_margins.{tier}")
        for tier in TIERS
    }
    if any(not 0 <= value < 1 for value in margins.values()):
        raise ProtocolError("artifact 마진은 0 이상 1 미만이어야 합니다.")
    coefficient_raw = _object(
        root["type_safety_coefficients"], "artifact.type_safety_coefficients"
    )
    if set(coefficient_raw) != set(UPGRADE_MODEL_IDS):
        raise ProtocolError("artifact 유형별 계수의 모델 집합이 올바르지 않습니다.")
    coefficients = {}
    for model_id in UPGRADE_MODEL_IDS:
        label = f"artifact.type_safety_coefficients.{model_id}"
        table = _object(coefficient_raw[model_id], label)
        if set(table) != set(TYPES):
            raise ProtocolError(f"{label}의 유형 집합이 올바르지 않습니다.")
        values = {
            type_id: _number(table[type_id], f"{label}.{type_id}")
            for type_id in TYPES
        }
        # 1 미만이면 비용을 줄여 잡아 조용히 예산을 넘길 수 있습니다.
        if any(value < 1 for value in values.values()):
            raise ProtocolError(f"{label}의 계수는 1 이상이어야 합니다.")
        coefficients[model_id] = values
    policy_id = root["policy_id"]
    policy_digest = root["policy_sha256"]
    if not isinstance(policy_id, str) or not policy_id:
        raise ProtocolError("artifact.policy_id가 올바르지 않습니다.")
    if (
        not isinstance(policy_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", policy_digest) is None
    ):
        raise ProtocolError("artifact.policy_sha256가 올바르지 않습니다.")
    training_summary = _object(root["training_summary"], "artifact.training_summary")
    return HashRegexArtifact(
        hash_bins=hash_bins,
        feature_mean=mean,
        feature_scale=scale,
        score_heads={
            model_id: _head(score_raw[model_id], length, f"score_heads.{model_id}")
            for model_id in MODEL_IDS
        },
        log_cost_heads={
            model_id: _head(cost_raw[model_id], length, f"log_cost_heads.{model_id}")
            for model_id in MODEL_IDS
        },
        global_margins=margins,
        type_safety_coefficients=coefficients,
        policy_id=policy_id,
        policy_digest=policy_digest,
        training_summary=dict(training_summary),
    )


def load_artifact(path: Path) -> HashRegexArtifact:
    return parse_artifact(load_json(path))


def _linear(head: LinearHead, values: Sequence[float]) -> float:
    return head.intercept + math.fsum(
        coefficient * value
        for coefficient, value in zip(head.coefficients, values)
    )


def predict_episode(
    episode: Episode, artifact: HashRegexArtifact
) -> Tuple[Mapping[str, float], Mapping[str, float]]:
    raw = raw_feature_vector(episode, artifact.hash_bins)
    standardized = tuple(
        (value - mean) / scale
        for value, mean, scale in zip(
            raw, artifact.feature_mean, artifact.feature_scale
        )
    )
    scores = {
        model_id: min(1.0, max(0.0, _linear(artifact.score_heads[model_id], standardized)))
        for model_id in MODEL_IDS
    }
    costs = {
        model_id: math.exp(
            min(50.0, max(-50.0, _linear(artifact.log_cost_heads[model_id], standardized)))
        )
        for model_id in MODEL_IDS
    }
    light = costs[MODEL_IDS[0]]
    costs[MODEL_IDS[1]] = max(costs[MODEL_IDS[1]], light * (1.0 + 1e-12))
    costs[MODEL_IDS[2]] = max(
        costs[MODEL_IDS[2]], costs[MODEL_IDS[1]] * (1.0 + 1e-12)
    )
    return scores, costs


def safety_coefficient(
    type_probabilities: Sequence[float],
    model_id: str,
    coefficients: Mapping[str, Mapping[str, float]],
) -> float:
    """유형 확률로 가중평균한 비용 안전계수. light는 추가비용이 0이라 1.0."""

    table = coefficients.get(model_id)
    if table is None:
        return 1.0
    return math.fsum(
        probability * table[type_id]
        for type_id, probability in zip(TYPES, type_probabilities)
    )


def select_models(
    predicted_scores: Sequence[Mapping[str, float]],
    predicted_costs: Sequence[Mapping[str, float]],
    type_vectors: Sequence[Sequence[float]],
    *,
    budget_multiplier: float,
    global_margin: float,
    type_safety_coefficients: Mapping[str, Mapping[str, float]],
) -> Tuple[Tuple[str, ...], float]:
    """Select one model per row with a batch-level Lagrangian budget.

    제약은 전체 비용이 아니라 승급 추가비용에 겁니다. 전량 light면 비용비율이
    정확히 1.0이므로 초과가 구조적으로 불가능하고, 초과 위험은 오로지 승급분에서만
    발생하기 때문입니다. 같은 안전계수를 전체 비용에 곱하면 여유분 삭감률이
    등급마다 크게 달라져(1.25배 등급이 4배 등급보다 훨씬 심하게 조입니다) 의도한
    보수성과 어긋납니다.
    """

    if (
        len(predicted_scores) != len(predicted_costs)
        or len(predicted_scores) != len(type_vectors)
        or not predicted_scores
    ):
        raise ValueError("예측과 유형 벡터는 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if not 0 <= global_margin < 1:
        raise ValueError("global_margin은 0 이상 1 미만이어야 합니다.")
    light_id = MODEL_IDS[0]
    light_total = math.fsum(row[light_id] for row in predicted_costs)
    headroom = (
        light_total * max(0.0, budget_multiplier - 1.0) * (1.0 - global_margin)
    )
    # log 공간 회귀는 지수화하면 기하평균에 가까워 합계를 체계적으로 과소추정합니다.
    # 출력 토큰 분산이 큰 모델일수록 편향이 크고, 유형별로 승급 비용 배수가 10배에서
    # 126배까지 벌어져 전역 계수 하나로는 어느 쪽에 맞춰도 다른 쪽이 크게 틀립니다.
    # 보정한 비용은 제약뿐 아니라 선택 기준에도 씁니다. 제약에만 쓰면 라우터가
    # 과소추정된 비용을 보고 고른 뒤 제약에서만 벌을 받아 판단이 어긋납니다.
    inflated = [
        {
            model_id: max(0.0, costs[model_id] - costs[light_id])
            * safety_coefficient(types, model_id, type_safety_coefficients)
            for model_id in MODEL_IDS
        }
        for costs, types in zip(predicted_costs, type_vectors)
    ]
    adjusted = [
        {
            model_id: costs[light_id] + extra[model_id]
            for model_id in MODEL_IDS
        }
        for costs, extra in zip(predicted_costs, inflated)
    ]

    def choose(penalty: float) -> Tuple[Tuple[str, ...], float]:
        selected = []
        for scores, costs in zip(predicted_scores, adjusted):
            model_id = max(
                MODEL_IDS,
                key=lambda candidate: (
                    scores[candidate]
                    - penalty * costs[candidate] / light_total,
                    -MODEL_IDS.index(candidate),
                ),
            )
            selected.append(model_id)
        extra = math.fsum(
            row[model_id] for row, model_id in zip(inflated, selected)
        )
        return tuple(selected), extra

    selected, extra = choose(0.0)
    if extra > headroom:
        low = 0.0
        high = 1.0
        selected, extra = choose(high)
        while extra > headroom and high < 2**60:
            low = high
            high *= 2.0
            selected, extra = choose(high)
        for _iteration in range(80):
            middle = (low + high) / 2.0
            candidate, candidate_extra = choose(middle)
            if candidate_extra <= headroom:
                high = middle
                selected, extra = candidate, candidate_extra
            else:
                low = middle
    if extra > headroom:
        selected = tuple(light_id for _row in predicted_scores)
    predicted_total = math.fsum(
        costs[model_id] for costs, model_id in zip(predicted_costs, selected)
    )
    return selected, predicted_total / light_total


def make_hash_regex_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    artifact: HashRegexArtifact,
    tier: str,
) -> HashRegexPlan:
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if artifact.policy_id != policy.policy_id:
        raise ProtocolError("artifact와 정책의 policy_id가 다릅니다.")
    if artifact.policy_digest != policy_sha256(policy):
        raise ProtocolError("artifact와 현재 정책의 SHA-256이 다릅니다.")
    predictions = [predict_episode(episode, artifact) for episode in inputs.episodes]
    scores = [item[0] for item in predictions]
    costs = [item[1] for item in predictions]
    # 특징 계산과 중복이지만 90초 한도에 여유가 커서 구조를 단순하게 둡니다.
    types = [type_vector(episode_text(episode)) for episode in inputs.episodes]
    margin = artifact.global_margins[tier]
    selected, ratio = select_models(
        scores,
        costs,
        types,
        budget_multiplier=float(policy.tiers[tier].budget_multiplier),
        global_margin=margin,
        type_safety_coefficients=artifact.type_safety_coefficients,
    )
    submission = Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=tuple(
            Decision(episode.episode_id, model_id)
            for episode, model_id in zip(inputs.episodes, selected)
        ),
    )
    return HashRegexPlan(
        submission=parse_submission(submission_to_dict(submission)),
        predicted_budget_ratio=ratio,
        global_margin=margin,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="학습된 regex·feature-hashing baseline 라우터"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
        artifact = load_artifact(args.artifact)
        plan = make_hash_regex_submission(inputs, policy, artifact, args.tier)
        write_submission_atomic(args.output, plan.submission)
    except (OSError, ProtocolError, ValueError, json.JSONDecodeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(
        "OK: "
        f"{args.tier} 제출 파일을 생성했습니다 "
        f"(예측 비용 비율 {plan.predicted_budget_ratio:.6f}, "
        f"마진 {plan.global_margin:.4f})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
