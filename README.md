# Toy AES · 한국어 서술형 글의 어법과 구체성 예측

[과제 명세](https://github.com/aa106206/toy_aes/blob/151d2e774e7bb052dd3eadbba5aca1efed3e93b7/README.md)와 [공식 코드](https://github.com/ssuai/toy_aes)를 바탕으로 두 특성의 1~5점 점수를 예측한다.
어법은 짧은 표기에도 영향을 받지만 설명의 구체성은 질문과 답변의 관계에 따라 달라질 수 있다.
그래서 문자 묶음의 점수를 유지하면서, 글 전체의 특징을 읽는 신경망을 어법과 구체성에 하나씩 뒀다.
신경망의 순전파, 손실, 역전파, Adam은 NumPy로 구현했다. scikit-learn은 벡터화·차원 축소·표준화·분할·기준선 및 평가에 사용했다.

**공식 시험 QWK는 어법 0.5690, 구체성 0.4213이다.** 두 특성 모두 문자 Ridge보다 QWK와 MSE가 높았다.
공식 시험에는 [시드 17의 확정 모델](configs/current.json)만 기준선 3개와 함께 평가했다. 후속 실험 수치는 검증 전용이다.

### 보고서의 근거를 찾는 방법

| 보고서 | 공개한 결과 | 재현 명령 또는 출력 |
|---|---|---|
| 2쪽 모델 구조와 보정 | [특징](src/features.py) · [신경망](src/neural.py) · [학습](src/train.py) | `python scripts/reproduce.py train` → `runs/reproduction/manifest.json` |
| 표 3·4와 그림 1 | [공식 시험 24행](results/test_metrics.csv) | 모델 확정 후 아래의 시험 명령 → `test_complete.json` |
| 표 5와 은닉층 비교 | [검증 대조군](results/validation_and_group.csv) · [시드별 변동](results/seed_stability.csv) | `python scripts/validation.py controls` → `validation` |
| 표 6과 글 길이 분석 | [점수 집단](results/specificity_groups_val.csv) · [길이 보정 전후 상관](results/novelty_length_correlations.csv) | 같은 명령 → `description.groups`, `description.length_correlations` |
| 표 7과 모델 간 QWK 차이 | [채점자 점수 차이](results/rater_disagreement_val.csv) · [짝지은 비교](results/paired_bootstrap_val.csv) | 같은 명령 → `description.rater_gap`, `prompt_bootstrap` |
| 표 8과 후속 분석 | [후속 결과](results/supplement_aggregate.csv) · [차이의 신뢰구간](results/supplement_bootstrap.csv) | `python scripts/validation.py followup` → `validation`, `group`, `prompt_bootstrap` |

각 CSV는 당시의 집계 기록이다. 재현 명령은 보고서에 인용한 값들을 JSON으로 기록한다.
검증용 명령은 시험 명령과 독립적이다. 데이터가 없어도 패키지 설치 후 단위 테스트와 공개 집계표 검산을 할 수 있다.

## 공식 모델 재현

Python 3.12.13, Apple Silicon, BLAS 최대 4개 스레드로 실행했다. 아래 명령은 저장소 최상위에서 실행한다.
[AI Hub 서술형 글쓰기 평가 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71818)는 각자 이용 승인을 받아 내려받는다.
원본은 저장소 밖에 둔다. 경로에는 Training과 Validation이 함께 들어 있어야 한다. 분할 seed는 42로 고정한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py --data "/path/to/71818" --seed 42
```

이미 prepare.py가 만든 train 25,570편, val 2,841편, test 4,000편이 data/ 아래에 있으면 다음부터 실행한다.

```bash
python -m unittest discover -s tests -v
python scripts/reproduce.py train
```

단위 테스트는 두 모델의 기울기, 입력에서 ID·정답 배제, 검증 자료 변환 전후의 전처리 기준, 고정 파일 변경 감지, 공식 집계표의 일관성을 검사한다.
train 명령은 train에서만 어휘·IDF·SVD·스케일러와 모델을 학습한다.
신경망 seed는 17이다. val에서 보정 전 평균 QWK로 epoch를 선택하고, 특성별 25쌍의 선형 보정 후보를 비교한다.
동일 환경에서는 28번째 epoch가 선택되며 보정한 검증 QWK는 어법 0.587372, 구체성 0.420495다.
실행 환경 및 반올림 경계에서 미세한 차이가 생길 수 있다. runs/reproduction/에 검증 예측, val_metrics.json, 네 모델과 파일 해시를 담은 manifest.json이 생긴다.

**모델과 평가 계획을 확정한 뒤** 독립 재현 환경에서 다음 명령을 한 번만 실행한다. 추가 모델 탐색에 test를 사용하지 않는다.

```bash
python scripts/reproduce.py test
```

test 단계는 저장된 해시를 확인한 뒤 가중치를 불러온다. 글·지시문·핵심어만 모델에 넣고, ID와 예측의 정렬을 확인한 뒤 기준선 3개와 함께
원본 evaluate.py의 --ci 1000 --json 옵션으로 평가한다. runs/reproduction/final_test.csv 열은 id,expression_2,content_2 순서다.
전체 결과는 같은 폴더의 test_complete.json에 저장된다. 기존 학습 결과는 덮어쓰지 않으며 평가가 완료되면 다시 열지 않는다.
train/val 기준선만 확인할 때는 python scripts/baseline_val.py를 사용한다. 원본 baseline.py를 직접 실행하면 test도 평가한다.

| 공식 test | 어법 QWK | 구체성 QWK | 어법 MSE | 구체성 MSE |
|---|---:|---:|---:|---:|
| 문자 Ridge · 전체 | 0.4812 | 0.2535 | 0.7141 | 0.5408 |
| NumPy · 전체 | 0.5690 | 0.4213 | 0.7542 | 0.6703 |
| NumPy · seen | 0.5869 | 0.4418 | 0.7351 | 0.6071 |
| NumPy · unseen | 0.4032 | 0.2362 | 0.9046 | 1.1686 |

[전체 공식 평가표](results/test_metrics.csv)에 세 기준선, 두 특성, 각 부분집합의 QWK와 95% 구간, MSE, Exact, Human을 담았다.
QWK는 반올림한 예측과 두 채점자 각각의 이차 가중 카파를 평균한다. MSE는 1~5로 제한한 실수 예측과 두 채점자 평균의 제곱오차다.
보고서에서 두 특성 QWK의 단순평균은 탐색 및 비교를 위한 요약값이다.

## 별도 검증 실험

아래 명령은 각각 독립적이다. train과 val만 사용하며, 공식 모델과 test 평가 결과를 덮어쓰지 않는다.

```bash
python scripts/validation.py controls
python scripts/validation.py supplement
python scripts/validation.py followup
```

- controls는 공식 모델의 독립·공유 은닉층, 신규 어절 특징 제거를 seed 17·29·43으로 비교한다. 관계 특징 제거, Huber, 자모, 문자 직접 경로 제거, 지시문별 재표집, 학습 자료 안의 지시문 분리 실험도 포함한다.
- supplement는 공식 평가 이후 별도로 실시한 50회 탐색에서 채택한 46번째 설정을 검증한다. 신경망은 supplement/, 설정은 configs/supplement.json에 있다. 검증 QWK는 어법 0.633778, 구체성 0.422514다. 이 모델로 공식 test를 평가하지 않았다.
- followup은 후속 모델의 초기화 3개, 게이트 제거, 지시문 분리와 재표집을 재현한다. controls와 followup의 지시문 분할은 달라 두 실험 사이의 점수를 직접 비교하지 않는다.

**표 6에서 글 길이를 고려한 방법**은 특징과 점수 각각에 대해 학습 자료에서 `1, log(1+어절 수), log(1+어절 수)²`로 최소제곱 회귀를 하는 것이다.
검증 자료에서 각 관측값과 회귀 예측값의 차이를 구한 뒤 그 차이끼리 피어슨 상관을 계산했다. 이 계산은 분석용이며 모델의 입력이나 점수 보정에 사용하지 않았다.

**신뢰구간**은 비교 대상에 따라 구분했다. 공식 시험 결과는 원본 평가기로 글을 1,000회 복원 추출한 각 모델의 QWK 구간이다.
검증 자료에서 두 모델을 비교할 때는 지시문 54개를 복원 추출하고 같은 글에서 두 모델의 QWK 차이를 구했다.
controls는 시드 2026으로 1,000회, followup은 시드 20261211로 2,000회 반복했다. `prompt_bootstrap`은 차이의 2.5·97.5 백분위수다.
공식 모델을 고른 후의 대조 실험과 후속 50회 탐색은 시험 모델을 교체하는 데 쓰지 않았다.

각 명령은 runs/ 아래에 명령 이름과 같은 JSON을 쓴다. [선택 과정](results/selection.csv), [검증 대조군](results/validation_and_group.csv),
[후속 50회 탐색 이력](results/search_50.csv), [후속 확인 결과](results/supplement_aggregate.csv)는 집계 기록이다. 주어진 명령은 확정한 모델과 대조 실험을 재현하며, 과거의 자동 탐색을 재실행하지 않는다.

## 파일 안내

- prepare.py, evaluate.py, baseline.py는 과제 원본이다. src/features.py는 두 모델이 공유하는 특징, src/neural.py와 src/train.py는 공식 모델, src/finalization.py는 고정된 대조 실험을 구현한다.
- 모델 입력에는 글과 지시문·핵심어만 사용한다. id는 예측 정렬, prompt_id는 집단 분할 및 분석에만 쓴다. 채점자 점수는 정답 또는 분석에만 사용한다.
- 데이터, 학습 어휘, 개별 예측과 모델 파일은 로컬에만 둔다. 코드와 실험 정리에 생성형 AI를 활용했다.
