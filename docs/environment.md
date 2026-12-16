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

| 구성 요소 | 실행 조건 |
|---|---|
| BM25 | 프로젝트 루트 기준 `data/processed/krv_chunks.jsonl` |
| Exact Dense | `data/chroma_local`의 `bible_krv_e5_small_ef500` 컬렉션. BM25와 동일한 청크 버전 사용 |
| 임베딩 | 현재 사용자 캐시에 `intfloat/multilingual-e5-small` 준비. CPU 및 오프라인 로딩 |
| 생성 | 로컬 Ollama 0.40.22에서 `qwen2.5:3b` 사용. 주소는 `127.0.0.1:11434` |
| 통합 점검 | 고정 해시의 v3 dev 데이터 필요. 브라우저 점검은 Windows Chrome 추가 필요 |

승인된 로컬 자산을 준비한 뒤 `python -B -m scripts.check_api`로 검색과 JSON·SSE 응답을 확인한다. 서비스는 `python -B -m app.api.main`으로 시작하고 브라우저에서 `http://127.0.0.1:8000/`을 연다. 종료는 Ctrl+C다. 8-6 비교용 비식별 결과 파일은 품질 회귀 검사에서 별도로 사용한다.

## Docker 적용 판단

현재 지원 기준은 Windows Native로 유지한다. 이 환경에서 Docker CLI를 찾지 못해 Linux 이미지 빌드와 실행은 미검증이다. 컨테이너 도입 전 확인할 사항은 다음과 같다.

1. Linux x86_64용 의존성을 별도로 해석하고 CPU용 Torch 설치 구성을 검증한다. linux_candidates는 설치된 Windows 휠의 조건부 의존성을 Linux 조건으로 계산한 참고 목록이다. 현재 Torch에서 CUDA 관련 패키지와 Triton 등 7개가 추가로 표시된다.
2. FastAPI와 Ollama가 각각 루프백 주소를 사용한다. 호스트 Ollama와 연결하려면 컨테이너에서 접근할 수 있는 전용 경로와 설정이 필요하다. API의 컨테이너 내부 수신 주소도 조정하고 호스트 공개 범위는 127.0.0.1로 제한한다. 변경 후 Host·Origin 검사와 Python 소켓 감사 정책을 함께 검증한다.
3. 빌드 컨텍스트는 필요한 소스와 패키지 명세만 허용한다. 원문, 평가 결과, 인증정보, 모델 및 DB는 이미지에서 제외한다. 청크와 모델 캐시는 읽기 전용 마운트를 우선하고 Chroma는 격리한 복사본으로 쓰기 요구와 호환성을 확인한다.
4. 네이티브 환경과 같은 dev 순위와 보류 동작, 서비스 초기화, 메모리 사용량을 검증한 뒤 지원 범위를 결정한다. Chrome E2E 및 PowerShell 기반 자원 측정은 Windows 전용이다.
