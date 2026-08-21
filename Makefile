# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

# 팀 로컬 개발용 단축 명령입니다. 공식 제출 절차는 docs/SUBMISSION.md를 따릅니다.

PY ?= python3
TRAINED ?= baselines/hash-regex-router.v1.json
ARTIFACT ?= $(TRAINED)
IMAGE ?= my-router:hashregex
BUILD ?= build
VENV_DATA ?= .venv-data
VENV_TRAIN ?= $(BUILD)/venv-train
# 고정된 numpy==2.0.2는 Python 3.13까지만 휠을 제공하므로 학습 venv만 따로 지정합니다.
PY_TRAIN ?= /usr/bin/python3
TIERS := fast balanced premium

export PYTHONPATH := src

.PHONY: help test data train toy score image runtime verify clean-build

help:
	@echo "make test     표준 라이브러리 테스트 실행"
	@echo "make data     공개 Train/Dev 입력 생성 (네트워크 필요, 최초 1회)"
	@echo "make train    Train으로 재학습 → $(TRAINED)"
	@echo "make toy      toy 3문항으로 hash-regex 실행 + 채점"
	@echo "make score    Train/Dev 전체로 hash-regex 실행 + 채점 (요약 출력)"
	@echo "make image    제출 컨테이너 이미지 빌드 (linux/arm64)"
	@echo "make runtime  공식 자원 한도(2코어/2GiB/90초) 검사"
	@echo "make verify   test + score + image + runtime 전체"
	@echo ""
	@echo "변수: ARTIFACT=$(ARTIFACT) IMAGE=$(IMAGE)"

test:
	$(PY) -m unittest discover -s tests -p 'test_*.py'

# python.org 파이썬은 시스템 인증서를 쓰지 않으므로 certifi 경로를 넘깁니다.
$(VENV_DATA):
	$(PY) -m venv $(VENV_DATA)
	$(VENV_DATA)/bin/pip install --quiet \
	  -r data/sources/requirements-materialize-public-data.txt certifi

data: $(VENV_DATA)
	SSL_CERT_FILE=$$($(VENV_DATA)/bin/python -c 'import certifi; print(certifi.where())') \
	  $(VENV_DATA)/bin/python tools/materialize_public_data.py

# 학습에만 NumPy를 쓰고 제출 이미지에는 넣지 않습니다.
$(VENV_TRAIN):
	$(PY_TRAIN) -m venv $(VENV_TRAIN)
	$(VENV_TRAIN)/bin/pip install --quiet -r baselines/requirements-train.txt

train: $(VENV_TRAIN)
	@mkdir -p $(dir $(TRAINED))
	PYTHONPATH=src:baselines $(VENV_TRAIN)/bin/python baselines/train_hash_regex.py \
	  --input data/materialized/train/inputs.json \
	  --outcomes data/train/outcomes.json \
	  --validation-input data/materialized/dev/inputs.json \
	  --validation-outcomes data/dev/outcomes.json \
	  --artifact $(TRAINED) \
	  --report $(BUILD)/hash-regex/train-report.json

toy:
	@mkdir -p $(BUILD)/toy-submission
	@for tier in $(TIERS); do \
	  $(PY) baselines/hash_regex.py \
	    --input data/toy/inputs.json \
	    --artifact $(ARTIFACT) \
	    --tier $$tier \
	    --output $(BUILD)/toy-submission/$$tier.json || exit 1; \
	done
	$(PY) -m ossp_router.cli self-check \
	  --input data/toy/inputs.json \
	  --outcomes data/toy/outcomes.json \
	  --submissions $(BUILD)/toy-submission \
	  --report $(BUILD)/toy-report.json

score:
	@for split in train dev; do \
	  mkdir -p $(BUILD)/full/$$split; \
	  for tier in $(TIERS); do \
	    $(PY) baselines/hash_regex.py \
	      --input data/materialized/$$split/inputs.json \
	      --artifact $(ARTIFACT) \
	      --tier $$tier \
	      --output $(BUILD)/full/$$split/$$tier.json || exit 1; \
	  done; \
	  $(PY) -m ossp_router.cli self-check \
	    --input data/materialized/$$split/inputs.json \
	    --outcomes data/$$split/outcomes.json \
	    --submissions $(BUILD)/full/$$split \
	    --report $(BUILD)/full/$$split-report.json || exit 1; \
	done
	@$(PY) tools/summarize_report.py $(BUILD)/full/train-report.json $(BUILD)/full/dev-report.json

image:
	docker build --pull --platform linux/arm64 \
	  --file container/Dockerfile --tag $(IMAGE) .

runtime:
	$(PY) tools/check_runtime.py \
	  --image $(IMAGE) \
	  --report $(BUILD)/runtime-check-report.json

verify: test score image runtime

clean-build:
	rm -rf $(BUILD)
