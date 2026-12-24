# Bible RAG 실행 환경과 Docker 검토

## Windows 기준 환경

Windows Native, Conda Python 3.12.15, pip 26.2.2에서 확인했다. 저장소 루트에서 실행한다. 새 환경 설치에는 패키지 저장소 접근 또는 미리 준비한 휠이 필요하다. 기존 환경을 확인할 때는 설치 단계를 건너뛴다.

```powershell
conda create -n bible-rag python=3.12.15
conda activate bible-rag
python -m pip install -r requirements.txt
```

## 오프라인 점검

```powershell
python -c "import sys; print(sys.executable)"
python -B -m scripts.check_environment
python -B -m pytest -q --disable-plugin-autoload -p no:cacheprovider --import-mode=importlib tests scripts/test_evaluator.py --tb=short
```

점검 스크립트는 Windows 및 Python 버전, requirements.txt의 138개 고정 버전, pip check 결과를 확인한다. missing은 누락, changed는 버전 차이, extra는 pip 외 추가 설치 항목이다. 기준과 차이가 있거나 점검에 실패하면 종료 코드 1을 반환한다. 추가 패키지는 환경 차이를 나타내며 실행 장애 여부는 테스트로 판단한다. 패키지 목록에는 설치 파일 해시와 Conda 시스템 라이브러리 버전이 포함되지 않는다.

## 로컬 서비스 준비

2026-12-24 기준 `requirements.txt`는 Windows x64 개발 환경 전체를 재현하기 위한 목록이다. 주석으로 나눈 그룹은 용도 안내이며 개별 설치 단위로 검증하지 않았다. 개발 도구와 과거 연동 모듈에서 사용하는 패키지도 포함한다. 로컬 웹 서비스에는 OpenAI API 키가 필요 없다. 새 환경 설치, Linux 및 GPU용 PyTorch는 이번 대조에서 검증하지 않았다.

| 구성 요소 | 실행 조건 |
|---|---|
| BM25 | 프로젝트 루트 기준 `data/processed/krv_chunks.jsonl` |
| Exact Dense | `data/chroma_local`의 `bible_krv_e5_small_ef500` 컬렉션. BM25와 동일한 청크 버전 사용 |
| 임베딩 | 현재 사용자 캐시에 `intfloat/multilingual-e5-small` 준비. CPU 및 오프라인 로딩 |
| 생성 | Ollama 서버 0.40.25, Python 클라이언트 0.6.3. 기본 모델은 `qwen3.5:9b` (확인 ID `56671c2ab938`, 표시 크기 6.6GB). 주소는 `127.0.0.1:11434` |
| 8012 비교 앱 | 8000 공통 자산과 `data/bible.db`, 사건 목록·검토 보고서·고정 승인본·로컬 검토 이력이 필요하다. 본문 복원 예산은 2,048토큰이다. [검토 환경](domain_catalog_v1.md) |
| 임베딩 비교 | `BAAI/bge-m3`는 `models/bge-m3`에서 오프라인 로드한다. `scripts.benchmark_dual_hybrid`는 별도 실험에서 생성된 E5-small과 BGE-M3의 고정 보고서 및 행렬도 필요하다. 두 웹 서버는 E5-small만 사용한다. |
| 수동 검토 | Python의 Tkinter와 데스크톱 세션이 필요하다. Chrome과 Tk는 requirements.txt로 설치되지 않는다. |
| 통합 점검 | 고정 해시의 v3 dev 데이터 필요. 브라우저 점검은 Windows Chrome 추가 필요 |

`scripts.check_environment`는 Python 환경만 검사한다. Ollama 서버와 모델은 `ollama --version`, `ollama list`로 확인한다. 모델 태그는 [공통 설정](../app/rag/model_config.py)과 대조한다. 이전 3B·7B 모델을 사용하는 과거 평가와 현재 9B 평가를 구분한다.

승인된 로컬 자산을 준비한 뒤 `python -B -m scripts.check_api`로 검색과 JSON·SSE 응답을 확인한다. 서비스는 `python -B -m app.api.main`으로 시작하고 브라우저에서 `http://127.0.0.1:8000/`을 연다. 종료는 Ctrl+C다. 8-6 비교용 비식별 결과 파일은 품질 회귀 검사에서 별도로 사용한다.

### 새 복제본에서 첫 실행

1. [데이터 출처와 이용 조건](licenses.md)을 확인하고 프로젝트가 사용하는 개역한글 JSONL을 로컬 `data/raw/krv/krv_holybible.jsonl`에 준비한다. GitHub의 현재 브랜치에는 이 입력 파일이 없다.
2. `intfloat/multilingual-e5-small`과 Ollama의 `qwen3.5:9b`를 로컬에 준비한다. 인덱스 생성 전에 E5 모델 캐시가 준비됐는지 확인한다.
3. 저장소 루트에서 아래 앞 두 명령으로 정규화와 검증을 실행한다. 검증 출력에서 오류 0건과 예상 구절 수 31,101개를 확인한 뒤 나머지 두 명령으로 청크와 로컬 인덱스를 만든다. 검증 도구는 오류와 구절 수 차이를 출력한다.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:ANONYMIZED_TELEMETRY = "False"
python -B -m scripts.normalize_data
python -B -m scripts.validate_data
python -B -m scripts.build_chunks
python -B -m scripts.build_local_vector_store
```

위 절차는 새 로컬 데이터 경로에서 한 번 실행하는 기준이다. 기존 인덱스는 저장된 ID를 건너뛰므로, 다른 버전의 청크로 바꿀 경우 기존 컬렉션과 섞이지 않도록 별도 준비가 필요하다.

4. 로컬 Ollama가 실행 중인 상태에서 `python -B -m app.api.main`을 실행하고 `http://127.0.0.1:8000/`에서 검색과 답변을 확인한다. 검색·생성 벤치마크를 재현하려면 별도로 고정 평가 자산을 준비한다.

## Docker 적용 판단

현재 지원 기준은 Windows Native로 유지한다. 이 환경에서 Docker CLI를 찾지 못해 Linux 이미지 빌드와 실행은 미검증이다. 컨테이너 도입 전 확인할 사항은 다음과 같다.

1. Linux x86_64용 의존성을 별도로 해석하고 CPU용 Torch 설치 구성을 검증한다. linux_candidates는 설치된 Windows 휠의 조건부 의존성을 Linux 조건으로 계산한 참고 목록이다. 현재 Torch에서 CUDA 관련 패키지와 Triton 등 7개가 추가로 표시된다.
2. FastAPI와 Ollama가 각각 루프백 주소를 사용한다. 호스트 Ollama와 연결하려면 컨테이너에서 접근할 수 있는 전용 경로와 설정이 필요하다. API의 컨테이너 내부 수신 주소도 조정하고 호스트 공개 범위는 127.0.0.1로 제한한다. 변경 후 Host·Origin 검사와 Python 소켓 감사 정책을 함께 검증한다.
3. 빌드 컨텍스트는 필요한 소스와 패키지 명세만 허용한다. 원문, 평가 결과, 인증정보, 모델 및 DB는 이미지에서 제외한다. 청크와 모델 캐시는 읽기 전용 마운트를 우선하고 Chroma는 격리한 복사본으로 쓰기 요구와 호환성을 확인한다.
4. 네이티브 환경과 같은 dev 순위와 보류 동작, 서비스 초기화, 메모리 사용량을 검증한 뒤 지원 범위를 결정한다. Chrome E2E 및 PowerShell 기반 자원 측정은 Windows 전용이다.
