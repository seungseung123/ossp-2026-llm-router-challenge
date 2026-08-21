# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Print a compact table from one or more self-check report files."""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional, Sequence


TIERS = ("fast", "balanced", "premium")
LIMITS = {"fast": Decimal("1.25"), "balanced": Decimal("2"), "premium": Decimal("4")}


def _round6(value: str) -> str:
    return f"{Decimal(value):.6f}"


def _tier_line(tier: str, report: Any) -> str:
    entry = report["tiers"][tier]
    ratio = Decimal(entry["budget_ratio"])
    limit = LIMITS[tier]
    if not entry["budget_passed"]:
        flag = "예산 초과 → 0점"
    elif entry["near_budget"]:
        flag = "한도 95% 이상"
    else:
        flag = ""
    counts = entry["model_counts"]
    return (
        f"  {tier:9s} {_round6(entry['tier_score'])}"
        f"  비용 {ratio:.6f}/{limit}"
        f"  light/ax31/k1 {counts['ax31-light']}/{counts['ax31']}/{counts['axk1-think']}"
        f"  {flag}"
    )


def summarize(path: Path) -> str:
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = [f"{report['split']} ({path})", *(_tier_line(tier, report) for tier in TIERS)]
    lines.append(f"  최종 점수 {_round6(report['final_score'])}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="self-check 보고서의 등급별 점수와 예산 비율을 요약합니다."
    )
    parser.add_argument("reports", type=Path, nargs="+")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        for path in args.reports:
            print(summarize(path))
    except (OSError, KeyError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
