# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Container entry point for one-tier prompt routing (hash-regex router)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import hash_regex
from ossp_router.protocol import (
    TIERS,
    ProtocolError,
    load_bundled_policy,
    load_input,
    load_policy,
)

ARTIFACT_PATH = Path(__file__).parent / "hash-regex-router.v1.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="router-run")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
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
        artifact = hash_regex.load_artifact(ARTIFACT_PATH)
        plan = hash_regex.make_hash_regex_submission(
            inputs, policy, artifact, args.tier
        )
        hash_regex.write_submission_atomic(args.output, plan.submission)
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
