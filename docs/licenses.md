# 사용 자료와 라이선스 점검

2026-12-16 기준 공개 배포처와 Windows 설치 환경에서 확인한 항목이다. 검토 범위는 로컬 연구·평가용 프로젝트와 현재 Git 추적 목록이다.

## 성경 본문과 데이터

**성경전서 개역한글판 (대한성서공회)** · 데이터 제공 [crizin/bible-db](https://github.com/crizin/bible-db)

대한성서공회는 1961년 발행한 성경전서 개역한글판의 저작재산권 보호기간이 2011년 12월 31일에 소멸했다고 안내한다. 데이터 제공처는 개역한글판의 출처 명시와 본문 보존을 요청하며, 수집·변환 스크립트에는 MIT를 명시한다. 이 안내의 대상 역본은 개역한글판이다. [대한성서공회](https://www.bskorea.or.kr/bbs/content.php?co_id=subpage2_3_4_1&device=pc) · [데이터 제공처 NOTICE](https://github.com/crizin/bible-db/blob/main/NOTICE)

현재 브랜치는 data/raw/krv의 부속 파일 3개와 data/evaluation의 파일 65개를 추적한다. 원자료 JSONL 두 파일은 로컬과 이전 커밋에 남아 있다. 파일명 기준 집계다. 공개 유지 여부를 검토할 때 실제 출처·버전, 원문 보존 여부, 수집처별 이용 조건과 평가 파일의 내용을 확인한다. [공개 범위 점검](publication.md)

## 모델

| 용도 | 배포처의 라이선스 표시 |
|---|---|
| 기본 생성·장절 추정 Qwen3.5 9B | 배포 전 사용 모델의 약관 확인 필요 |
| 오프라인 비교 임베딩 BAAI/bge-m3 | 로컬 비교 실험용. 배포 전 사용 모델의 약관 확인 필요 |
| 과거 기준선 [Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b) | Qwen Research License |
| 과거 비교·자동 채점 [Qwen2.5 7B](https://ollama.com/library/qwen2.5:7b) | Apache-2.0 |
| 기본·비교 임베딩 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), [base](https://huggingface.co/intfloat/multilingual-e5-base) | MIT |
| 비교 재정렬 [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | Apache-2.0 |

3B 약관 1(i)와 2조는 허용 목적을 연구·평가로 한정하고 상업적 사용 시 별도 라이선스를 요청하도록 한다. 모델이나 파생물을 제품·서비스에 포함해 제공할 때는 3조의 재배포 조건도 검토한다. 공개 시연이나 상용 서비스에 적용하기 전에 실제 운영 목적과 제공 형태를 확인한다. [Qwen 3B 약관](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)

## Python과 프로젝트 코드

[패키지 점검표](python-licenses.csv)는 requirements.txt의 버전과 설치된 배포 메타데이터를 대조한 결과다. License-Expression 또는 License 필드를 packaging으로 해석한 114개는 SPDX, 분류 정보만 확인한 19개는 classifier로 표시했다. overrides, protobuf, rank-bm25, tiktoken, transformers 등 5개는 review다. 분류 정보만으로는 세부 버전과 예외를 확정하기 어렵다. 휠이나 컨테이너를 배포할 때는 실제 포함한 패키지와 번들 구성 요소의 LICENSE 및 NOTICE를 대조한다.

프로젝트 자체 코드의 라이선스 선택은 권리자 결정 사항이다. 현재 Git 추적 목록에서 루트 LICENSE를 확인하지 못했다. 서드파티 표기와 별도로 자체 코드의 사용·수정·재배포 범위를 정해야 한다.

## 배포 형태별 고지

| 배포 형태 | 함께 확인할 고지 |
|---|---|
| 소스·문서·합성 테스트 | 이 문서와 패키지 점검표를 포함한다. 성경 출처와 모델 배포처를 표기하고, 외부 코드나 자료를 포함하면 해당 원본 고지를 보존한다. |
| 패키지 휠·컨테이너 | 실제 포함된 패키지와 번들 라이브러리의 LICENSE·NOTICE 및 재배포 조건을 확인한다. 현재 소스 공개본 범위에는 포함되지 않는다. |
| 모델 파일·서빙 이미지 | 모델별 약관을 확인하고 실제 포함하거나 제공하는 형태에 필요한 고지를 적용한다. 현재 소스 공개본 범위에는 포함되지 않는다. |

### 2026-12-24 사건 목록 v1 이용 조건 점검

위 대한성서공회 표와 crizin/bible-db NOTICE의 KRV 항목을 다시 확인했다. 1961년 개역한글판에 한해 출처를 **성경전서 개역한글판 (대한성서공회)** 으로 표시하고 본문을 그대로 유지한다. 제목·별칭·요약과 생성 답변은 본문과 구분한다. 이 확인은 현재 공개된 공지 기준이다. 로컬 수집본의 정확한 revision, 편집한 목록 파일의 배포 승인 또는 다른 역본의 조건까지 확인한 것은 아니다. 원문·검토 이력·승인본은 로컬에 유지한다.
