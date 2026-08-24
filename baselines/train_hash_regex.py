# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Train the public hash-regex router without retaining per-episode rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised by the CLI error path
    np = None

import hash_regex
from ossp_router.heuristic import episode_text
from ossp_router.protocol import (
    MODEL_IDS,
    TIERS,
    InputBatch,
    Outcome,
    OutcomeBatch,
    ProtocolError,
    RoutingPolicy,
    load_bundled_policy,
    load_input,
    load_outcomes,
    load_policy,
    policy_sha256,
)
from ossp_router.scoring import score_submissions


# 한 유형의 비용이 예측보다 이만큼 넘게 어긋나면 예측이 무너진 것이므로,
# 계수를 무한정 키우는 대신 상한을 두고 마진 쪽에서 흡수합니다.
TYPE_COEFFICIENT_CAP = 5.0
MARGIN_LOW = 0.05
MARGIN_HIGH = 0.15
# 예산 한도의 이 비율 아래에 머무는 가장 작은 마진을 고릅니다. OOF 사용률은 Dev보다
# 약 5%p 낙관적으로 나오고(선택 편향이 홀드아웃에서 더 크게 드러남), 채점셋에서
# 다시 그만큼 밀릴 수 있으므로 두 단계분을 미리 뺀 값입니다. 한도에 붙여
# 놓으면 작은 분포 차이에도 넘어가므로, 점수가 아니라 사용률로 정합니다.
TARGET_BUDGET_USAGE = {"fast": 0.85, "balanced": 0.85, "premium": 0.82}
MARGIN_SEARCH_MAX = 0.80
MARGIN_SEARCH_STEPS = 76
SENSITIVITY_SEARCH_STEPS = 51


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError(
            "학습에는 NumPy가 필요합니다. "
            "baselines/requirements-train.txt를 설치해 주세요."
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _outcome_cost(outcome: Outcome, policy: RoutingPolicy) -> float:
    rates = policy.models[outcome.model_id]
    unit = Decimal(policy.token_unit)
    cost = (
        rates.fixed_cost
        + Decimal(outcome.input_tokens) * rates.input_token_rate / unit
        + Decimal(outcome.output_tokens) * rates.output_token_rate / unit
    )
    result = float(cost)
    if not math.isfinite(result) or result <= 0:
        raise ProtocolError("학습 outcome의 모델 비용은 0보다 커야 합니다.")
    return result


def _training_matrix(
    inputs: InputBatch,
    outcomes: OutcomeBatch,
    policy: RoutingPolicy,
    hash_bins: int,
) -> Tuple[Any, Any]:
    _require_numpy()
    if inputs.schema_version != outcomes.schema_version:
        raise ProtocolError("Train 입력과 outcome의 schema_version이 다릅니다.")
    if inputs.challenge_id != outcomes.challenge_id or inputs.split != outcomes.split:
        raise ProtocolError("Train 입력과 outcome의 실행 메타데이터가 다릅니다.")
    outcome_index = {
        (outcome.episode_id, outcome.model_id): outcome
        for outcome in outcomes.outcomes
    }
    expected = {
        (episode.episode_id, model_id)
        for episode in inputs.episodes
        for model_id in MODEL_IDS
    }
    if set(outcome_index) != expected:
        raise ProtocolError("Train outcome 행렬이 입력과 모델 전체를 포함하지 않습니다.")
    matrix = np.asarray(
        [
            hash_regex.raw_feature_vector(episode, hash_bins)
            for episode in inputs.episodes
        ],
        dtype=np.float64,
    )
    targets = []
    for episode in inputs.episodes:
        rows = [outcome_index[(episode.episode_id, model_id)] for model_id in MODEL_IDS]
        scores = [float(row.score) for row in rows]
        log_costs = [math.log(_outcome_cost(row, policy)) for row in rows]
        targets.append(scores + log_costs)
    return matrix, np.asarray(targets, dtype=np.float64)


def _fit_ridge(matrix: Any, targets: Any, alpha: float) -> Tuple[Any, Any, Any, Any]:
    _require_numpy()
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (matrix - mean) / scale
    intercept = targets.mean(axis=0)
    centered = targets - intercept
    rows, columns = standardized.shape
    if rows <= columns:
        system = standardized @ standardized.T + alpha * np.eye(rows)
        coefficients = standardized.T @ np.linalg.solve(system, centered)
    else:
        system = standardized.T @ standardized + alpha * np.eye(columns)
        coefficients = np.linalg.solve(system, standardized.T @ centered)
    return mean, scale, intercept, coefficients


def _predict_ridge(
    matrix: Any,
    mean: Any,
    scale: Any,
    intercept: Any,
    coefficients: Any,
) -> Any:
    return (matrix - mean) / scale @ coefficients + intercept


def _select_alpha(
    matrix: Any,
    targets: Any,
    fold_ids: Sequence[int],
    *,
    folds: int,
    candidates: Sequence[float],
) -> Tuple[float, Any, Mapping[str, float]]:
    _require_numpy()
    best = None
    diagnostics: Dict[str, float] = {}
    for alpha in candidates:
        predictions = _oof_by_group(
            matrix, targets, fold_ids, folds=folds, alpha=alpha
        )
        score_mse = float(np.mean((predictions[:, : len(MODEL_IDS)] - targets[:, : len(MODEL_IDS)]) ** 2))
        cost_mse = float(np.mean((predictions[:, len(MODEL_IDS) :] - targets[:, len(MODEL_IDS) :]) ** 2))
        objective = score_mse + 0.05 * cost_mse
        diagnostics[format(alpha, ".12g")] = objective
        rank = (objective, alpha)
        if best is None or rank < best[0]:
            best = (rank, alpha, predictions)
    assert best is not None
    return best[1], best[2], diagnostics


def _episode_labels(inputs: InputBatch) -> Tuple[str, ...]:
    """프롬프트 텍스트만으로 출처 유형을 복원합니다.

    공개 입력에는 문항별 출처 라벨이 없지만 9개 출처의 프롬프트 형식이 뚜렷하게
    달라 규칙으로 되살릴 수 있습니다. AIME만은 구별할 신호가 없어
    deepmind-math로 흡수되며, 두 유형의 승급가치가 같은 방향(둘 다 최상위)이라
    라우팅 결정이 같은 쪽으로 갑니다.
    """

    return tuple(
        hash_regex.label_source(episode_text(episode))
        for episode in inputs.episodes
    )


def _content_folds(texts: Sequence[str], folds: int) -> Tuple[int, ...]:
    """프롬프트 내용 해시로 fold를 나눕니다.

    유형별 안전계수는 '그 유형을 학습한 모델이 같은 유형의 새 문항에서 비용을
    얼마나 빗맞히는가'를 재야 합니다. 실제 채점셋에도 학습에서 본 유형이 대부분일
    것이기 때문입니다. 유형을 통째로 빼는 방식은 처음 보는 유형에서의 오차를 재게
    되는데, 그건 분포 이동이라 _loso_margin이 따로 담당합니다. 둘을 같은 방식으로
    재면 같은 위험을 두 번 세어 필요 이상으로 조입니다.

    입력 순서가 아니라 내용으로 나누므로 문항 순서가 바뀌어도 결과가 같습니다.
    """

    return tuple(hash_regex._stable_hash(text) % folds for text in texts)


def _oof_by_group(
    matrix: Any,
    targets: Any,
    fold_ids: Sequence[int],
    *,
    folds: int,
    alpha: float,
) -> Any:
    _require_numpy()
    predictions = np.empty_like(targets)
    ids = np.asarray(fold_ids)
    for fold in range(folds):
        validation = ids == fold
        if not validation.any() or validation.all():
            continue
        mean, scale, intercept, coefficients = _fit_ridge(
            matrix[~validation], targets[~validation], alpha
        )
        predictions[validation] = _predict_ridge(
            matrix[validation], mean, scale, intercept, coefficients
        )
    return predictions


def _costs_from_log(values: Any) -> Any:
    _require_numpy()
    model_count = len(MODEL_IDS)
    return np.exp(np.clip(values[:, model_count:], -50.0, 50.0))


def _extra_costs(values: Any) -> Any:
    """승급했을 때의 추가비용. light 기준이라 light 열은 빠집니다."""

    costs = _costs_from_log(values)
    return costs[:, 1:] - costs[:, :1]


def _type_safety_coefficients(
    targets: Any,
    oof_predictions: Any,
    labels: Sequence[str],
    fold_ids: Sequence[int],
    *,
    folds: int,
    cap: float,
) -> Mapping[str, Mapping[str, float]]:
    """유형·모델별 비용 과소추정 배수를 최악 fold 기준으로 구합니다.

    문항 단위가 아니라 합계 비율로 계산합니다. 예산 제약이 합계에 걸리기
    때문입니다. 평균이나 분위수가 아니라 최댓값을 쓰는 이유는 fold가 다섯 개뿐이라
    분위수 추정이 불안정하고, 예산 초과 손실이 비대칭(해당 등급 0점)이기
    때문입니다.
    """

    _require_numpy()
    actual_extra = _extra_costs(targets)
    predicted_extra = _extra_costs(oof_predictions)
    ids = np.asarray(fold_ids)
    label_array = np.asarray(labels)
    table: Dict[str, Dict[str, float]] = {}
    for index, model_id in enumerate(hash_regex.UPGRADE_MODEL_IDS):
        observed: Dict[str, float] = {}
        for label in sorted(set(labels)):
            # 계수는 log 공간 회귀의 체계적 편향을 되돌리는 보정입니다. 안전은
            # 등급별 사용률 목표가 따로 담당하므로, 최악 fold 대신 fold 평균을 써
            # 같은 위험을 두 번 세지 않습니다.
            ratios = []
            for fold in range(folds):
                mask = (label_array == label) & (ids == fold)
                if not mask.any():
                    continue
                denominator = float(predicted_extra[mask, index].sum())
                numerator = float(actual_extra[mask, index].sum())
                if denominator <= 0.0 or numerator <= 0.0:
                    continue
                ratios.append(numerator / denominator)
            average = sum(ratios) / len(ratios) if ratios else 1.0
            observed[label] = min(cap, max(1.0, average))
        # 관측되지 않은 유형과 unknown은 가장 위험한 유형으로 취급합니다.
        fallback = max(observed.values(), default=1.0)
        full = {type_id: observed.get(type_id, fallback) for type_id in hash_regex.TYPES}
        full["unknown"] = fallback
        table[model_id] = full
    return table


def _loso_margin(
    matrix: Any,
    targets: Any,
    labels: Sequence[str],
    *,
    alpha: float,
    low: float,
    high: float,
    already_covered: float = 1.0,
) -> float:
    """유형 하나를 통째로 빼고 학습해 분포 이동 여유를 잡습니다.

    baseline은 Dev에서 비용비율 3.99였다가 채점셋에서 4.2로 밀려 한도를
    넘었습니다. 이 정도 폭은 표본 노이즈보다 채점셋 구성이 공개셋과 다르다는
    신호로 보는 편이 안전하므로, 처음 보는 유형에서의 과소추정을 여유로
    환산합니다.
    """

    _require_numpy()
    label_array = np.asarray(labels)
    actual_extra = _extra_costs(targets)
    shift = 1.0
    for label in sorted(set(labels)):
        held = label_array == label
        if held.all() or not held.any():
            continue
        mean, scale, intercept, coefficients = _fit_ridge(
            matrix[~held], targets[~held], alpha
        )
        predicted = _predict_ridge(
            matrix[held], mean, scale, intercept, coefficients
        )
        denominator = float(_extra_costs(predicted).sum())
        numerator = float(actual_extra[held].sum())
        if denominator <= 0.0 or numerator <= 0.0:
            continue
        shift = max(shift, numerator / denominator)
    # 처음 보는 유형에는 unknown 계수가 이미 곱해지므로 그만큼은 빼고 남은 몫만
    # 마진으로 잡습니다. 그러지 않으면 같은 위험을 두 번 세게 됩니다.
    residual = shift / max(1.0, already_covered)
    return min(high, max(low, residual - 1.0))


def _prediction_rows(predictions: Any) -> Tuple[Sequence[Mapping[str, float]], Sequence[Mapping[str, float]]]:
    """행렬 예측을 select_models가 받는 문항별 매핑으로 바꿉니다."""

    model_count = len(MODEL_IDS)
    scores = []
    costs = []
    for row in predictions:
        score_row = {
            model_id: min(1.0, max(0.0, float(row[index])))
            for index, model_id in enumerate(MODEL_IDS)
        }
        cost_row = {
            model_id: math.exp(
                min(50.0, max(-50.0, float(row[model_count + index])))
            )
            for index, model_id in enumerate(MODEL_IDS)
        }
        light = cost_row[MODEL_IDS[0]]
        cost_row[MODEL_IDS[1]] = max(cost_row[MODEL_IDS[1]], light * (1.0 + 1e-12))
        cost_row[MODEL_IDS[2]] = max(
            cost_row[MODEL_IDS[2]], cost_row[MODEL_IDS[1]] * (1.0 + 1e-12)
        )
        scores.append(score_row)
        costs.append(cost_row)
    return scores, costs


def _calibrate_tier_margins(
    targets: Any,
    oof_predictions: Any,
    texts: Sequence[str],
    policy: RoutingPolicy,
    type_coefficients: Mapping[str, Mapping[str, float]],
    *,
    base_margin: float,
    target_usage: Mapping[str, float],
) -> Tuple[Mapping[str, float], Mapping[str, Any]]:
    """등급마다 예산 사용률 목표를 지키는 가장 작은 마진을 찾습니다.

    라그랑주 선택은 '비용 대비 점수가 좋은' 문항을 고르는데, 그건 비용이 과소추정된
    문항을 골라내는 것과 같습니다. 그래서 평균 문항 기준으로 맞춘 계수만으로는
    선택된 부분집합에서 모자랄 수 있고, 여유분이 작은 등급일수록 심합니다. 이
    선택 편향은 실제로 선택을 돌려봐야 보이므로 OOF 예측으로 시뮬레이션합니다.
    """

    _require_numpy()
    predicted_scores, predicted_costs = _prediction_rows(oof_predictions)
    vectors = [hash_regex.type_vector(text) for text in texts]
    actual = _costs_from_log(targets)
    light_actual = float(actual[:, 0].sum())
    # 아래에서 위로 훑어 목표를 지키는 가장 작은 마진을 고릅니다. 여유분이 작은
    # 등급은 자동으로 더 조여지고, 유형별 계수가 이미 두껍게 덮는 등급은 풀립니다.
    floor = min(base_margin, MARGIN_LOW)
    candidates = [
        floor + (MARGIN_SEARCH_MAX - floor) * index / (MARGIN_SEARCH_STEPS - 1)
        for index in range(MARGIN_SEARCH_STEPS)
    ]
    margins: Dict[str, float] = {}
    reports: Dict[str, Any] = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        chosen = None
        for margin in candidates:
            selected, _predicted_ratio = hash_regex.select_models(
                predicted_scores,
                predicted_costs,
                vectors,
                budget_multiplier=multiplier,
                global_margin=margin,
                type_safety_coefficients=type_coefficients,
            )
            columns = [MODEL_IDS.index(model_id) for model_id in selected]
            total = float(actual[np.arange(actual.shape[0]), columns].sum())
            usage = (total / light_actual) / multiplier
            if usage <= target_usage[tier]:
                chosen = (margin, usage, total / light_actual)
                break
        if chosen is None:
            chosen = (MARGIN_SEARCH_MAX, float("nan"), float("nan"))
        margins[tier] = chosen[0]
        reports[tier] = {
            "global_margin": chosen[0],
            "oof_budget_usage": chosen[1],
            "oof_budget_ratio": chosen[2],
            "budget_multiplier": multiplier,
        }
    return margins, reports


def _calibrate_premium_sensitivity(
    targets: Any,
    oof_predictions: Any,
    texts: Sequence[str],
    policy: RoutingPolicy,
    type_coefficients: Mapping[str, Mapping[str, float]],
    *,
    margin: float,
    target_usage: float,
) -> Tuple[float, Mapping[str, Any]]:
    """premium에서 유형별 계수를 얼마나 덜 세게 걸지 정합니다.

    계수는 '평균 문항 기준으로 비용이 이만큼 과소추정된다'를 되돌리는 보정이라,
    부풀린 값으로 예산을 채우면 실제 지출은 그보다 적게 나옵니다. 여유분이 좁은
    등급에서는 그 보수성이 그대로 필요하지만, 여유분이 3배인 premium은 예측이
    빗나가도 흡수할 폭이 넓어 같은 강도로 조이면 예산을 남긴 채 멈춥니다.

    민감도를 낮출수록 계수가 1.0에 가까워져 사용률이 올라가므로, 낮은 쪽부터 훑어
    목표 사용률을 지키는 가장 작은 값(가장 공격적인 값)을 고릅니다.
    """

    _require_numpy()
    predicted_scores, predicted_costs = _prediction_rows(oof_predictions)
    vectors = [hash_regex.type_vector(text) for text in texts]
    actual = _costs_from_log(targets)
    light_actual = float(actual[:, 0].sum())
    multiplier = float(policy.tiers["premium"].budget_multiplier)
    chosen = None
    for index in range(SENSITIVITY_SEARCH_STEPS):
        sensitivity = index / (SENSITIVITY_SEARCH_STEPS - 1)
        selected, _predicted_ratio = hash_regex.select_models(
            predicted_scores,
            predicted_costs,
            vectors,
            budget_multiplier=multiplier,
            global_margin=margin,
            type_safety_coefficients=type_coefficients,
            coefficient_sensitivity=sensitivity,
        )
        columns = [MODEL_IDS.index(model_id) for model_id in selected]
        total = float(actual[np.arange(actual.shape[0]), columns].sum())
        usage = (total / light_actual) / multiplier
        if usage <= target_usage:
            chosen = (sensitivity, usage, total / light_actual)
            break
    if chosen is None:
        # 계수를 온전히 걸어도 목표를 못 지키면 마진 쪽에서 이미 잡고 있어야 합니다.
        chosen = (1.0, float("nan"), float("nan"))
    return chosen[0], {
        "coefficient_sensitivity": chosen[0],
        "oof_budget_usage": chosen[1],
        "oof_budget_ratio": chosen[2],
        "global_margin": margin,
        "budget_multiplier": multiplier,
    }


def _head_dict(intercept: float, coefficients: Any) -> Mapping[str, Any]:
    return {
        "intercept": float(intercept),
        "coefficients": [float(value) for value in coefficients],
    }


def _artifact_dict(
    *,
    hash_bins: int,
    policy: RoutingPolicy,
    mean: Any,
    scale: Any,
    intercept: Any,
    coefficients: Any,
    global_margins: Mapping[str, float],
    type_safety_coefficients: Mapping[str, Mapping[str, float]],
    premium_coefficient_sensitivity: float,
    training_summary: Mapping[str, Any],
) -> Mapping[str, Any]:
    model_count = len(MODEL_IDS)
    return {
        "artifact_type": hash_regex.ARTIFACT_TYPE,
        "schema_version": 1,
        "feature_version": hash_regex.FEATURE_VERSION,
        "hash_algorithm": "fnv1a64-signed-word-1-2",
        "hash_bins": hash_bins,
        "dense_feature_names": list(hash_regex.DENSE_FEATURE_NAMES),
        "model_ids": list(MODEL_IDS),
        "policy_id": policy.policy_id,
        "policy_sha256": policy_sha256(policy),
        "feature_mean": [float(value) for value in mean],
        "feature_scale": [float(value) for value in scale],
        "score_heads": {
            model_id: _head_dict(intercept[index], coefficients[:, index])
            for index, model_id in enumerate(MODEL_IDS)
        },
        "log_cost_heads": {
            model_id: _head_dict(
                intercept[model_count + index],
                coefficients[:, model_count + index],
            )
            for index, model_id in enumerate(MODEL_IDS)
        },
        "global_margins": {
            tier: float(global_margins[tier]) for tier in TIERS
        },
        "type_safety_coefficients": {
            model_id: {
                type_id: float(type_safety_coefficients[model_id][type_id])
                for type_id in hash_regex.TYPES
            }
            for model_id in hash_regex.UPGRADE_MODEL_IDS
        },
        "premium_coefficient_sensitivity": float(premium_coefficient_sensitivity),
        "training_summary": dict(training_summary),
    }


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.chmod(0o644)
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def train(
    *,
    input_path: Path,
    outcomes_path: Path,
    artifact_path: Path,
    report_path: Path,
    policy: RoutingPolicy,
    hash_bins: int,
    requested_folds: int,
    alpha_candidates: Sequence[float],
    validation_input_path: Optional[Path] = None,
    validation_outcomes_path: Optional[Path] = None,
) -> Mapping[str, Any]:
    _require_numpy()
    inputs = load_input(input_path)
    outcomes = load_outcomes(outcomes_path)
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("Train 입력과 정책의 schema_version이 다릅니다.")
    if len(inputs.episodes) < 2:
        raise ValueError("학습에는 문항이 두 개 이상 필요합니다.")
    if requested_folds < 2:
        raise ValueError("OOF fold 수는 2 이상이어야 합니다.")
    if (validation_input_path is None) != (validation_outcomes_path is None):
        raise ValueError("Dev 입력과 outcome 경로는 함께 지정해야 합니다.")
    if not alpha_candidates or any(
        not math.isfinite(alpha) or alpha <= 0 for alpha in alpha_candidates
    ):
        raise ValueError("ridge alpha 후보는 0보다 큰 유한한 수여야 합니다.")
    dev_merged = False
    if validation_input_path is not None and validation_outcomes_path is not None:
        # Dev를 학습 표본에 합쳐 유효 표본을 1,760 -> 2,640으로 늘립니다. baseline이
        # 실패했던 지점은 'Dev 점수를 최대화하는 설정을 고르는 탐색'이었지, Dev
        # 행을 그냥 데이터로 쓰는 것 자체가 아닙니다. 여기서는 그런 탐색·선택
        # 과정이 전혀 없으므로 같은 위험이 재발하지 않습니다. 다만 이 순간부터
        # Dev는 내부에서 정답을 보여주는 홀드아웃이 아니게 되므로, 이후의 안전성
        # 확인은 저장소 밖 K-fold 스크립트로만 할 수 있습니다.
        validation_inputs = load_input(validation_input_path)
        validation_outcomes = load_outcomes(validation_outcomes_path)
        inputs = InputBatch(
            schema_version=inputs.schema_version,
            challenge_id=inputs.challenge_id,
            split=inputs.split,
            episodes=inputs.episodes + validation_inputs.episodes,
        )
        outcomes = OutcomeBatch(
            schema_version=outcomes.schema_version,
            challenge_id=outcomes.challenge_id,
            split=outcomes.split,
            outcomes=outcomes.outcomes + validation_outcomes.outcomes,
        )
        dev_merged = True
        merged_input_sha256 = _file_sha256(validation_input_path)
        merged_outcomes_sha256 = _file_sha256(validation_outcomes_path)
    folds = min(requested_folds, len(inputs.episodes))
    texts = [episode_text(episode) for episode in inputs.episodes]
    labels = _episode_labels(inputs)
    matrix, targets = _training_matrix(inputs, outcomes, policy, hash_bins)
    fold_ids = _content_folds(texts, folds)
    alpha, oof_predictions, alpha_diagnostics = _select_alpha(
        matrix,
        targets,
        fold_ids,
        folds=folds,
        candidates=alpha_candidates,
    )
    type_coefficients = _type_safety_coefficients(
        targets,
        oof_predictions,
        labels,
        fold_ids,
        folds=folds,
        cap=TYPE_COEFFICIENT_CAP,
    )
    margin = _loso_margin(
        matrix,
        targets,
        labels,
        alpha=alpha,
        low=MARGIN_LOW,
        high=MARGIN_HIGH,
        already_covered=min(
            type_coefficients[model_id]["unknown"]
            for model_id in hash_regex.UPGRADE_MODEL_IDS
        ),
    )
    global_margins, margin_reports = _calibrate_tier_margins(
        targets,
        oof_predictions,
        texts,
        policy,
        type_coefficients,
        base_margin=margin,
        target_usage=TARGET_BUDGET_USAGE,
    )
    premium_sensitivity, sensitivity_report = _calibrate_premium_sensitivity(
        targets,
        oof_predictions,
        texts,
        policy,
        type_coefficients,
        margin=global_margins["premium"],
        target_usage=TARGET_BUDGET_USAGE["premium"],
    )
    #premium_sensitivity = 0.3
    
    mean, scale, intercept, coefficients = _fit_ridge(matrix, targets, alpha)
    label_counts: Dict[str, int] = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    training_summary = {
        "num_episodes": len(inputs.episodes),
        "folds": folds,
        "ridge_alpha": alpha,
        "hash_bins": hash_bins,
        "input_sha256": _file_sha256(input_path),
        "outcomes_sha256": _file_sha256(outcomes_path),
        "optimizer": "numpy-ridge-groupkfold-loso-v2",
        "label_counts": dict(sorted(label_counts.items())),
        "loso_margin": margin,
        "dev_merged_into_training": dev_merged,
    }
    if dev_merged:
        # Dev가 학습 표본에 들어간 순간부터 내부에 남는 홀드아웃이 없습니다.
        # 아래 self-check는 학습에 쓴 데이터를 다시 채점하는 적합도 확인일 뿐,
        # 안전성·일반화 확인은 저장소 밖 K-fold 스크립트로 별도 수행해야 합니다.
        training_summary.update(
            {
                "validation_input_sha256": merged_input_sha256,
                "validation_outcomes_sha256": merged_outcomes_sha256,
            }
        )
    artifact_value = _artifact_dict(
        hash_bins=hash_bins,
        policy=policy,
        mean=mean,
        scale=scale,
        intercept=intercept,
        coefficients=coefficients,
        global_margins=global_margins,
        type_safety_coefficients=type_coefficients,
        premium_coefficient_sensitivity=premium_sensitivity,
        training_summary=training_summary,
    )
    artifact = hash_regex.parse_artifact(artifact_value)
    submissions = [
        hash_regex.make_hash_regex_submission(inputs, policy, artifact, tier).submission
        for tier in TIERS
    ]
    fitted_report = score_submissions(inputs, outcomes, submissions, policy)
    report = {
        "report_type": "ossp-hash-regex-training-v1",
        "policy_id": policy.policy_id,
        "policy_sha256": policy_sha256(policy),
        "training_summary": training_summary,
        "feature_dimension": matrix.shape[1],
        "alpha_objectives": alpha_diagnostics,
        "global_margins": global_margins,
        "tier_margin_calibration": margin_reports,
        "premium_sensitivity_calibration": sensitivity_report,
        "type_safety_coefficients": type_coefficients,
        "fitted_train_self_check": fitted_report,
    }
    _write_json_atomic(artifact_path, artifact_value)
    _write_json_atomic(report_path, report)
    return report


def _positive_float_list(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("alpha 목록을 해석할 수 없습니다.") from exc
    if not result or any(not math.isfinite(item) or item <= 0 for item in result):
        raise argparse.ArgumentTypeError("alpha는 0보다 큰 유한한 수여야 합니다.")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="공개 Train으로 regex·feature-hashing 선형 라우터를 학습합니다."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validation-input", type=Path)
    parser.add_argument("--validation-outcomes", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--hash-bins", type=int, default=hash_regex.DEFAULT_HASH_BINS)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--alphas",
        type=_positive_float_list,
        default=_positive_float_list("0.1,1,10,100"),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
        report = train(
            input_path=args.input,
            outcomes_path=args.outcomes,
            artifact_path=args.artifact,
            report_path=args.report,
            policy=policy,
            hash_bins=args.hash_bins,
            requested_folds=args.folds,
            alpha_candidates=args.alphas,
            validation_input_path=args.validation_input,
            validation_outcomes_path=args.validation_outcomes,
        )
    except (OSError, ProtocolError, RuntimeError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(
        "OK: hash-regex artifact를 생성했습니다 "
        f"(Train self-check {report['fitted_train_self_check']['final_score']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
