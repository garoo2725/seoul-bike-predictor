# Seoul Bike Predictor

서울시 공공자전거의 시간당 대여 수요를 탐색하고 회귀 모델로 예측하는 대학 데이터과학·인공지능 수업 개인 과제입니다. 프로젝트는 **서울시 전체의 시간당 대여 건수**를 대상으로 하며, 개별 대여소의 잔여 자전거 수나 실시간 혼잡도를 예측하지 않습니다.

## 프로젝트 목표

- 원본 CSV의 구조와 통계량을 탐색하고 그래프로 시각화합니다.
- 날짜, 시간, 날씨, 공휴일 및 운영 정보를 사용해 시간당 `Rented Bike Count`를 예측합니다.
- 저장된 학습 파이프라인으로 단일 시간 예측, 하루 시간대별 비교, 기상 시나리오 비교를 제공합니다.

## 데이터 출처와 이용 조건

- **공식 출처:** [UCI Machine Learning Repository — Seoul Bike Sharing Demand (Dataset 560)](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- **데이터셋 제작자:** Sathishkumar Veerappampalayam Easwaramoorthy (UCI 제작자 정보). UCI 권장 인용 형식의 저자 표기는 Easwaramoorthy, S.입니다.
- **권장 인용:** Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- **라이선스:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). 데이터를 재사용하거나 공유할 때 출처를 표시해야 합니다.
- **로컬 파일:** `data/SeoulBikeData.csv` — CP1252 인코딩, 8,760개 시간별 관측치, 14개 열, 2017-12-01부터 2018-11-30까지의 데이터입니다.

이 저장소는 UCI의 공식 페이지와 메타데이터에 표시된 정보만 데이터 출처·제작자·DOI·라이선스로 기재합니다. 관련 논문의 저자와 데이터셋 제작자를 혼동하지 않도록, 위 인용 정보는 UCI 데이터셋 페이지의 권장 인용을 따릅니다.

## 입력 변수와 예측 대상

`Rented Bike Count`가 타깃입니다. `Date` 원문은 모델 입력으로 사용하지 않고, 날짜에서 `DayOfWeek`(월요일=0)와 `Month`를 파생합니다.

| 구분 | 변수 | 설명 |
|---|---|---|
| 달력·운영 | `Hour`, `DayOfWeek`, `Month`, `Seasons`, `Holiday`, `Functioning Day` | 예측 날짜 및 시간, 계절, 공휴일, 대여 서비스 운영 여부 |
| 날씨 | `Temperature(°C)`, `Humidity(%)`, `Wind speed (m/s)`, `Visibility (10m)`, `Dew point temperature(°C)`, `Solar Radiation (MJ/m2)`, `Rainfall(mm)`, `Snowfall (cm)` | 해당 시간대의 관측 날씨 또는 시뮬레이션 입력 |
| 타깃 | `Rented Bike Count` | 서울시 전체에서 해당 시간에 대여된 자전거 수 |

학습 파이프라인은 수치형 날씨 8개와 범주형·달력 변수 6개를 받습니다. 날짜에서 추출한 요일·월은 범주형으로 처리하며 `Date`와 타깃은 피처에서 제외합니다.

## 주요 기능

### A. 시간당 대여량 예측

메뉴 `1`에서 날짜, 시간, 기상 변수, 공휴일 여부, 운영 여부를 입력합니다. 날짜에서 요일·월·계절을 자동 계산하고, 입력이 잘못되면 다시 받습니다. 빈 입력에는 기본값을 적용하고, 음수 예측은 0건으로 표시합니다.

### B. 시간대별 대여 수요 비교

메뉴 `2`에서 날짜와 날씨·운영 조건을 입력하고, 시간만 0시부터 23시까지 바꾸어 24개 값을 예측합니다. 표, 최고·최저 예상 시간, 일일 예상 합계를 출력하고 `figures/hourly_demand_prediction.png`에 선 그래프를 저장합니다. 이 기능은 **하루 24시간의 날씨가 입력한 값과 동일하다**고 가정한 시뮬레이션입니다.

### C. 기상 조건별 대여 수요 비교

메뉴 `3`에서 날짜, 시간, 공휴일 여부, 운영 여부를 공통 입력한 뒤 맑음·흐림·비·눈 시나리오별 기상값을 확인하거나 수정합니다. 계절별 데이터셋 통계와 관측 범위를 기본값에 반영하며, 각 변수는 입력 검증을 거칩니다. 맑음 시나리오를 기준으로 증감률을 계산하고, 기준 대여량이 0이면 계산 불가로 안내합니다. 결과 막대그래프는 `figures/weather_demand_comparison.png`에 저장됩니다.

기상 시나리오는 가상의 조건을 모델에 입력한 **시뮬레이션**입니다. 기상 변화의 인과적 효과를 측정하거나 실제 미래 수요를 보장하지 않습니다. 데이터셋에 봄·여름 적설 관측이 없어 해당 계절의 눈 시나리오는 이례적인 가상 조건으로 표시합니다.

메뉴 `0`은 프로그램을 종료합니다.

## 데이터 전처리와 모델 학습

`train.py`의 실행 결과에 근거한 처리 절차입니다.

1. CSV를 `cp1252` 인코딩으로 읽습니다.
2. 완전히 중복된 행은 제거하고, `%d/%m/%Y` 형식으로 날짜를 파싱합니다. 파싱할 수 없는 날짜와 타깃이 비어 있는 행은 제외합니다.
3. 타깃과 날씨 수치 열을 숫자형으로 변환하고, 날짜에서 요일·월을 만듭니다.
4. IQR 기준 이상치 후보를 확인합니다. 값이 실제 대여 급증이나 기상 관측일 수 있어 후보를 임의로 삭제하거나 자르지 않았습니다.
5. 80:20 무작위 분할(`random_state=42`) 후 학습 데이터에서만 5-fold 교차검증(`shuffle=True`, `random_state=42`)을 수행합니다.
6. `ColumnTransformer`와 `Pipeline` 안에서 수치형 결측치는 중앙값 대체와 `StandardScaler`, 범주형 결측치는 최빈값 대체와 `OneHotEncoder(handle_unknown="ignore")`로 처리합니다.
7. 다섯 회귀 모델의 교차검증 R²를 비교하고, 가장 유망한 기본 모델을 `GridSearchCV`로 제한된 범위에서 튜닝합니다. 최종 모델을 독립 평가 데이터에서 한 번 평가합니다.

원본 파일은 8,760행이며 결측치 0개, 중복 행 0개, 잘못된 날짜 0개, 타깃 결측 0개였습니다. IQR 이상치 후보 수는 열별로 다음과 같습니다(같은 행이 여러 열에서 셀 수 있습니다).

| 열 | 후보 개수 |
|---|---:|
| `Rented Bike Count` | 158 |
| `Temperature(°C)` | 0 |
| `Humidity(%)` | 0 |
| `Wind speed (m/s)` | 161 |
| `Visibility (10m)` | 0 |
| `Dew point temperature(°C)` | 0 |
| `Solar Radiation (MJ/m2)` | 641 |
| `Rainfall(mm)` | 528 |
| `Snowfall (cm)` | 443 |

## 실제 데이터 기술통계

`data/SeoulBikeData.csv`를 CP1252로 읽어 계산한 전체 수치형 변수의 요약입니다. 평균·표준편차·사분위수는 원본 데이터 기준이며, 반올림해 표시합니다.

| 변수 | 평균 | 표준편차 | 중앙값 | 최솟값 | 최댓값 |
|---|---:|---:|---:|---:|---:|
| 대여량 (건) | 704.602 | 644.997 | 504.5 | 0 | 3,556 |
| 시간 (시) | 11.500 | 6.923 | 11.5 | 0 | 23 |
| 기온 (°C) | 12.883 | 11.945 | 13.7 | -17.8 | 39.4 |
| 습도 (%) | 58.226 | 20.362 | 57 | 0 | 98 |
| 풍속 (m/s) | 1.725 | 1.036 | 1.5 | 0 | 7.4 |
| 가시거리 (10m) | 1,436.826 | 608.299 | 1,698 | 27 | 2,000 |
| 이슬점 온도 (°C) | 4.074 | 13.060 | 5.1 | -30.6 | 27.2 |
| 일사량 (MJ/m²) | 0.569 | 0.869 | 0.01 | 0 | 3.52 |
| 강수량 (mm) | 0.149 | 1.128 | 0 | 0 | 35 |
| 적설량 (cm) | 0.075 | 0.437 | 0 | 0 | 8.8 |

계절별 행 수는 봄 2,208, 여름 2,208, 가을 2,184, 겨울 2,160입니다. 공휴일이 아닌 행은 8,328개, 공휴일은 432개이며, 운영일은 8,465개, 미운영일은 295개입니다.

## 모델별 교차검증 결과

아래 값은 `results/model_comparison.csv`에 저장된 실제 5-fold CV R² 평균과 표준편차입니다.

| 모델 | CV R² 평균 ± 표준편차 |
|---|---:|
| LinearRegression | 0.694097 ± 0.009966 |
| Ridge | 0.694158 ± 0.009924 |
| DecisionTreeRegressor | 0.802938 ± 0.027327 |
| RandomForestRegressor | 0.897981 ± 0.010111 |
| GradientBoostingRegressor | 0.829854 ± 0.006723 |
| RandomForestRegressor (tuned) | **0.897996 ± 0.010266** |

최종 모델은 교차검증 결과로 선택한 튜닝된 `RandomForestRegressor`입니다. 실제 저장된 `results/evaluation_results.csv`의 독립 평가 결과는 다음과 같습니다.

| 평가 항목 | 실제 결과 |
|---|---:|
| 학습 행 수 | 7,008 |
| 평가 행 수 | 1,752 |
| 최종 CV R² 평균 | 0.897996 |
| 평가 데이터 R² | **0.901405** |
| 평가 데이터 MAE | 119.006332건 |
| 평가 데이터 RMSE | 202.679934건 |

최적 하이퍼파라미터는 `n_estimators=150`, `max_depth=None`, `min_samples_leaf=1`입니다. 이 결과에서 R² 0.8 목표를 넘었지만, 평가 방식과 데이터 범위를 고려해 실제 운영 성능을 보장하는 수치로 해석하면 안 됩니다.

## 실행 환경과 설치

실제 실행에 사용한 환경은 Python **3.11.18**과 아래 패키지 버전입니다. 버전은 현재 프로젝트 실행 환경에서 확인했으며 `requirements.txt`에 고정했습니다.

| 패키지 | 버전 |
|---|---:|
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |

macOS/Linux에서 가상환경을 만들고 의존성을 설치합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows에서는 가상환경 활성화 명령을 다음처럼 바꿉니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 실행 방법

프로젝트 루트에서 가상환경을 활성화한 다음 실행합니다.

```bash
# 데이터 탐색 및 PNG 그래프 생성
python explore.py

# 모델 학습, 평가, CSV/그래프/모델 저장
python train.py

# 저장된 model.joblib을 이용한 터미널 앱
python app.py
```

`train.py`는 실행 시 `model.joblib`, `results/`의 CSV 및 학습 관련 그림을 다시 생성합니다. `app.py`는 저장된 모델을 불러오며 재학습하지 않습니다. 이 프로젝트 제출 상태를 유지하려면 필요하지 않은 경우 `train.py`를 다시 실행하지 마세요.

## 프로젝트 구조

```text
.
├── README.md
├── requirements.txt
├── explore.py
├── train.py
├── app.py
├── model.joblib
├── data/
│   └── SeoulBikeData.csv
├── figures/
│   ├── hourly_average_rentals.png
│   ├── temperature_vs_rentals.png
│   ├── numeric_correlation_heatmap.png
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   ├── hourly_demand_prediction.png
│   └── weather_demand_comparison.png
└── results/
    ├── model_comparison.csv
    ├── evaluation_results.csv
    └── test_predictions.csv
```

## 기능 실행 확인 예시

아래 값은 현재 저장된 모델과 테스트 당시 입력으로 직접 확인한 결과입니다. 날짜 기본값은 테스트 환경의 `2026-12-04`, 공휴일은 `No Holiday`, 운영 여부는 `Yes`였습니다.

| 기능 | 테스트 입력 | 실제 출력 요약 |
|---|---|---|
| A | 12시, 기본 날씨 입력 | 시간당 약 653건 |
| B | 날짜·날씨·운영 조건 동일, 24시간 비교 | 최대 18시 2,116건, 최소 01시 455건, 일일 합계 20,669건 |
| C | 12시, 겨울, 공휴일 아님, 운영 중. 맑음 기온을 30°C로 직접 수정하고 나머지 시나리오는 기본값 사용 | 맑음 1,295건, 흐림 337건, 비 228건, 눈 167건. 맑음 대비 증감률은 각각 0.0%, -74.0%, -82.4%, -87.1% |

잘못된 날짜·시간·숫자·선택을 입력했을 때 재입력되는 것도 실행으로 확인했습니다. 그래프 파일 생성, 24개 시간대 출력, 시나리오 사용자 수정 입력, 기준 대여량이 0일 때 증감률을 계산 불가로 처리하는 경우도 점검했습니다.

## 해석상의 한계

- 데이터는 2017년 12월부터 2018년 11월까지의 과거 1년치입니다. 계절·운영 패턴이 현재와 다르면 예측 오차가 커질 수 있습니다.
- 학습·평가 및 교차검증은 시간 순서 분할이 아니라 무작위 분할입니다. 따라서 결과를 미래 시점에 대한 엄격한 시간 외 검증으로 볼 수 없습니다.
- 학습 데이터의 시간별 날씨 관측값을 미래 예측 시점의 날씨 예보 입력을 대신하는 값으로 사용했습니다. 평가에는 예보 오차가 반영되지 않아, 실제 예보를 넣으면 성능이 낮아질 수 있습니다.
- 기능 B는 하루 동안 기상 조건이 일정하다고 가정합니다. 기능 C의 가상 시나리오 비교는 상관관계 기반 모델 출력일 뿐, 기상 조건의 인과 효과를 보여주지 않습니다.
- 결과는 서울시 전체 시간당 대여량 예측입니다. 개별 대여소 수요, 실시간 혼잡도, 대여소별 잔여 자전거 수는 예측하지 않습니다.
- 기능 C의 봄·여름 눈 시나리오처럼 데이터에 관측되지 않은 조건은 외삽에 해당할 수 있습니다.

## GitHub 업로드 확인

핵심 코드, CSV, 결과 파일과 모델 파일이 프로젝트에 존재하고 Git에서 추적 중인 것을 확인했습니다. `model.joblib`은 **91,393,907 bytes (약 87.16 MiB)**입니다. GitHub의 일반 Git 저장소는 50 MiB 초과 파일에 경고를 표시하지만 100 MiB 초과 파일을 차단하므로, 현재 모델 파일은 제한 아래에 있어 직접 업로드할 수 있습니다. 다만 큰 바이너리는 clone 및 push가 무거워질 수 있어, 장기 관리에는 Git LFS 사용을 고려할 수 있습니다. [GitHub의 대용량 파일 제한 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)를 참고하세요.

이 README 변경과 새 `requirements.txt`는 아직 로컬 변경 상태이며, Git commit과 push는 저장소 관리자가 직접 수행합니다.
