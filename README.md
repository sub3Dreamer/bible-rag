# Bible RAG

한국어 개역한글(KRV) 성경을 검색하고, 검색된 구절을 근거로 답하는 로컬 RAG 포트폴리오입니다. 구절 검색과 질의응답을 한 화면에서 제공하며, 모델이 제출한 인용을 확인할 수 없으면 답변을 보류합니다.

| 실행 환경 | 검색 방식 | 기본 답변 모델 |
|---|---|---|
| [8000 · 기본 서비스](http://127.0.0.1:8000/) | Exact Dense + BM25 + RRF | Qwen3.5 9B (`qwen3.5:9b`) |
| [8012 · 실험 웹](http://127.0.0.1:8012/) | 기본 Hybrid와 자동 검색을 비교 | Qwen3.5 9B (`qwen3.5:9b`) |

두 환경 모두 질문 처리, 검색, 답변 생성과 인용 검증을 로컬에서 수행합니다. 런타임에 사용자 질문, 성경 원문, 검색 결과를 외부 LLM에 전송하지 않습니다.

## 실행하기

Windows Native와 Conda Python 3.12.15를 기준으로 검증했습니다. 저장소 루트에서 환경을 구성합니다.

```powershell
conda create -n bible-rag python=3.12.15
conda activate bible-rag
python -m pip install -r requirements.txt
python -B -m scripts.check_environment
```

새로 복제한 저장소에서 웹 데모를 실행하려면 개역한글 원자료와 모델을 로컬에 준비하고, 같은 원자료에서 BM25 청크와 Chroma 인덱스를 생성해야 합니다. 현재 GitHub 브랜치에는 원자료 JSONL과 인덱스가 포함되지 않습니다. 이미 준비된 자산이 있다면 그대로 사용할 수 있습니다. [첫 실행 준비 절차](docs/environment.md#새-복제본에서-첫-실행)

### 기본 서비스 실행

로컬 Ollama를 실행하고 `ollama list`에서 `qwen3.5:9b`를 확인한 뒤 FastAPI를 시작합니다.

```powershell
python -B -m app.api.main
```

브라우저에서 [로컬 화면](http://127.0.0.1:8000/)을 열면 구절 검색 결과를 순위순으로 볼 수 있습니다. 질문하기는 검색·생성·검증 상태를 표시하며, 완료된 답변의 인용을 누르면 구절 범위와 본문이 열립니다. FastAPI 종료는 실행 터미널에서 Ctrl+C입니다.

### 실험 웹 실행

8012는 로컬 Ollama의 `qwen3.5:9b`와 [사건 목록 검토 환경](docs/domain_catalog_v1.md#개발용-웹-비교)이 필요합니다. 서버 시작 시 검토 파일, 보고서, 초기 승인본 해시와 저장 이력을 검사합니다. 해당 자산이 없는 새 복제본에서는 8000부터 실행하세요.

```powershell
python -B -m scripts.compare_web
```

[실험 웹](http://127.0.0.1:8012/)에서 **선한 사마리아인 비유를 알려 주세요**를 입력하면 두 검색 경로를 비교할 수 있습니다.

1. 하단 실험 방식에서 **자동 검색**을 선택하고 **검색 비교**를 누릅니다. 왼쪽은 기본 Hybrid, 오른쪽은 자동 검색 결과입니다.
2. **사건 범위로 본문 복원**을 켜면 검색 순위와 별도로 답변에 사용할 본문을 확인할 수 있습니다. 이 사례에서는 누가복음 10장 25~37절을 복원했습니다.
3. **실험 답변 받기**를 누르면 선택된 경로, 답변 또는 보류 사유, 검증된 출처를 확인할 수 있습니다.

상단 **기본 Hybrid 질문**과 **기본 Hybrid 검색**은 실험 설정과 무관하게 기준선 검색을 사용합니다. 두 서버의 답변 생성과 8012의 장절 추정은 [공통 모델 설정](app/rag/model_config.py)을 사용합니다.

## 검색과 답변 생성

기본 Hybrid는 CPU에서 `intfloat/multilingual-e5-small`을 사용한 Exact Dense 검색과 BM25 검색으로 각각 후보 50개를 찾습니다. RRF(상수 10)로 두 순위를 결합해 상위 5개를 반환합니다. [아키텍처와 API](docs/architecture.md)

8012의 **자동 검색**은 다음 순서로 검색 경로를 고릅니다.

- **사건명이 한 항목과 일치하면** Dense·BM25·사건 후보를 1:1:1.5의 가중 RRF로 결합합니다. 본문 복원이 켜져 있으면 로컬 SQLite에서 등록 범위를 복원합니다. 본문이 누락되거나 문맥 예산을 넘으면 답변을 보류합니다.
- **사건을 특정할 수 없으면** Qwen3.5 9B가 질문과 성경 책 코드 목록으로 장절을 추정합니다. 로컬 KRV에 해당 범위가 존재하면 겹치는 청크를 우선 배치하고 나머지를 Hybrid 결과로 채웁니다. 추정에 실패하거나 범위가 유효하지 않으면 기본 순위를 유지합니다.

추정한 장절은 검색 후보로만 사용합니다. 답변은 실제로 확보한 KRV 본문을 근거로 생성하고, 인용과 출처를 검증한 뒤 제공합니다.

## 검증 결과

### 검색 성능

Gold Standard v3 dev의 답변 가능 28문항에 대해 상위 5개 검색 결과를 평가했습니다.

| 지표 | 기본 Hybrid | 8012 자동 검색 |
|---|---:|---:|
| Hit@5 | 78.57% (22/28) | 96.43% (27/28) |
| MRR@5 | 0.6107 | 0.8512 |
| Range Recall@5 | 76.79% | 94.64% |
| Verse Recall@5 | 64.16% | 92.38% |
| Full Coverage@5 | 46.43% (13/28) | 85.71% (24/28) |

2026-12-22 자동 검색 API를 1회 평가했을 때 28문항 모두 장절 추정 경로를 사용했습니다. 이 표만으로 사건 매칭의 추가 효과를 판단하기 어렵습니다. 비교 API 왕복 시간은 평균 1.31초, P95 1.43초였습니다. 별도 장절 추정 실험에서는 5문항의 첫 정답 순위가 하락했습니다. 기본 서비스는 기존 검색을 유지합니다.

### 생성 모델 비교

기본 Hybrid의 동일한 Top 5를 입력해 로컬 모델 5종을 비교한 기록입니다. 현재 서비스에는 9B만 필요합니다. 과거 3B 회귀 검사와 7B 자동 채점을 재현하려면 해당 모델을 별도로 준비해야 합니다. 인용 검증 통과와 정답 범위 적중은 답변 가능 28문항 기준입니다. 적중은 인용한 청크가 정답 범위와 겹친다는 뜻이며 답변 전체의 의미 정확도는 별도 평가가 필요합니다.

| Ollama 모델 | 인용 검증 통과 | 인용 범위 적중 | 평균 생성·검증 시간 |
|---|---:|---:|---:|
| `qwen2.5:3b` | 9 | 7 | 1.98초 |
| `qwen2.5:7b` | 12 | 11 | 4.00초 |
| `qwen3:8b` | 15 | 14 | 4.50초 |
| `qwen3.5:4b` | 18 | 17 | 2.84초 |
| `qwen3.5:9b` | 20 | 20 | 3.39초 |

Windows 11, RTX 4060 8GB, Ollama 0.40.25, 문맥 4,096토큰, 온도 0에서 모델별 1회 측정했습니다. 시간은 답변 불가 2문항을 포함한 dev 30문항 평균이며 초기 모델 적재와 검색 시간은 제외했습니다. 모든 모델이 답변 불가 2문항에서 답변을 보류했습니다. [실험 기록과 한계](DEVELOPMENT_STATUS.md) · [기존 실험 보고서](docs/experiments.md)

## 테스트

```powershell
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

실제 검색·JSON·SSE 점검과 Chrome 웹 점검에는 별도로 준비한 v3 평가 입력, 로컬 자산, Ollama가 필요합니다. 준비된 환경에서 `python -B -m scripts.check_api`와 `python -B -m scripts.check_browser`를 실행합니다. [환경과 실험 재현 조건](docs/environment.md)

8012 검토 환경에서는 다음 명령으로 Chrome 통합 검사, 장절 추정 단독 실험, 9B의 생성 및 사건 사례 평가를 각각 실행할 수 있습니다.

```powershell
python -B -m scripts.check_compare_web --generate
python -B -m scripts.benchmark_query_expansion --reference-only
python -B -m scripts.benchmark_generators --model qwen3.5:9b --event-probe
```

## 데이터 출처와 이용 조건

**성경전서 개역한글판 (대한성서공회)** · 데이터 제공 [crizin/bible-db](https://github.com/crizin/bible-db). 배포 전에는 데이터와 실제 사용 모델의 이용 조건을 각각 확인하세요. [라이선스 점검과 배포 전 확인 사항](docs/licenses.md)

## 12단계 검색 검증 결과

[독립 평가](docs/holdout_v1.md)에서 답변 가능한 24건의 Hit@5는 기본 Hybrid 11건, 자동 검색 20건입니다. 전체 범위 확보는 4건에서 12건으로 늘었고 양쪽 모두 답변 불가 6건을 보류했습니다. 검색 P95가 54.40ms에서 1058.12ms로 늘어 기본값은 유지합니다. 두 경로 모두 Qwen3.5 9B로 답변을 생성합니다. [실험 경로 구조](docs/architecture.md)와 [반복 생성 검증](docs/experiments.md)에서 검색 적중과 답변 품질을 구분합니다.
