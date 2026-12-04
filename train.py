import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# 이 파일의 위치를 기준으로 데이터, 결과, 모델을 저장합니다.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "SeoulBikeData.csv"
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_PATH = PROJECT_DIR / "model.joblib"

# 대여량을 예측할 때 사용할 날씨 관련 수치형 변수입니다.
NUMERIC_FEATURES = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]

# 시간과 달력, 운영 정보를 범주형 변수로 다룹니다.
CATEGORICAL_FEATURES = [
    "Hour",
    "DayOfWeek",
    "Month",
    "Seasons",
    "Holiday",
    "Functioning Day",
]
TARGET = "Rented Bike Count"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """결측치 처리와 변수 변환, 회귀 모델을 하나의 파이프라인으로 묶습니다."""
    # 수치형 변수는 중앙값으로 빈칸을 채우고 평균 0, 표준편차 1로 맞춥니다.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # 범주형 변수는 가장 자주 나오는 값으로 빈칸을 채운 뒤 원-핫 인코딩합니다.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # 각 변수 종류에 알맞은 전처리를 적용하고 회귀 모델을 연결합니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def count_iqr_outliers(data: pd.DataFrame) -> None:
    """IQR 기준으로 수치형 열의 이상치 후보 개수를 출력합니다."""
    print("\n[IQR outlier candidates]")
    for column in [TARGET, *NUMERIC_FEATURES]:
        values = data[column].dropna()
        if values.empty:
            print(f"{column}: no usable values")
            continue

        # 1사분위수와 3사분위수 범위 바깥의 값을 후보로 셉니다.
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)
        iqr = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * iqr
        upper_bound = third_quartile + 1.5 * iqr
        outlier_count = int(
            ((values < lower_bound) | (values > upper_bound)).sum()
        )
        print(f"{column}: {outlier_count}")


def get_parameter_grid(model_name: str) -> dict[str, list]:
    """교차검증에서 가장 좋은 기본 모델에 사용할 작은 탐색 범위를 반환합니다."""
    # 학습 시간을 줄이기 위해 최고 점수를 낸 모델 하나만 제한된 범위에서 튜닝합니다.
    parameter_grids = {
        "LinearRegression": {
            "model__fit_intercept": [True, False],
        },
        "Ridge": {
            "model__alpha": [0.1, 1.0, 10.0, 100.0],
        },
        "DecisionTreeRegressor": {
            "model__max_depth": [None, 15, 30],
            "model__min_samples_leaf": [1, 5, 10],
        },
        "RandomForestRegressor": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [None, 20],
            "model__min_samples_leaf": [1],
        },
        "GradientBoostingRegressor": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.05, 0.1],
        },
    }
    return parameter_grids[model_name]


def main() -> None:
    # 요청된 CP1252 인코딩으로 원본 CSV를 읽습니다.
    data = pd.read_csv(DATA_PATH, encoding="cp1252")
    required_columns = {
        "Date",
        "Hour",
        "Seasons",
        "Holiday",
        "Functioning Day",
        TARGET,
        *NUMERIC_FEATURES,
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV 파일에 필요한 열이 없습니다: {sorted(missing_columns)}")

    # 학습 전에 결측치와 중복 행의 수를 확인합니다.
    print(f"Loaded data shape: {data.shape}")
    print("\n[Missing values before cleaning]")
    print(data.isna().sum().to_string())
    duplicate_count = int(data.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count}")

    # 완전히 같은 행은 중복 학습을 막기 위해 제거합니다.
    data = data.drop_duplicates().copy()

    # 날짜가 올바르게 읽히지 않은 행은 요일과 월을 만들 수 없어 제외합니다.
    data["Date"] = pd.to_datetime(
        data["Date"],
        format="%d/%m/%Y",
        errors="coerce",
    )
    invalid_date_count = int(data["Date"].isna().sum())
    print(f"Rows with invalid dates removed: {invalid_date_count}")
    data = data.dropna(subset=["Date"]).copy()

    # 숫자형으로 읽히지 않은 값은 결측치로 바꿔 파이프라인에서 처리하게 합니다.
    for column in [TARGET, *NUMERIC_FEATURES]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # 정답인 대여량이 없는 행은 학습과 평가에 사용할 수 없어 제외합니다.
    missing_target_count = int(data[TARGET].isna().sum())
    print(f"Rows with missing targets removed: {missing_target_count}")
    data = data.dropna(subset=[TARGET]).copy()

    # 이상치 후보를 확인하되, 실제 수요 급증이나 기상 현상일 수 있어 임의로 삭제하지 않습니다.
    count_iqr_outliers(data)

    # 날짜 원본은 모델 입력에서 제외하고, 예측 전에 알 수 있는 요일과 월만 추출합니다.
    data["DayOfWeek"] = data["Date"].dt.day_of_week
    data["Month"] = data["Date"].dt.month
    print("\n[Feature missing values before pipeline imputation]")
    print(data[FEATURE_COLUMNS].isna().sum().to_string())

    # 날짜 원문과 대여량 타깃은 입력 변수에서 제외해 날짜 암기와 타깃 누수를 방지합니다.
    features = data[FEATURE_COLUMNS].copy()
    target = data[TARGET].copy()
    if TARGET in features.columns or "Date" in features.columns:
        raise ValueError("타깃 또는 원본 날짜 열이 입력 변수에 포함되었습니다.")

    # 평가 데이터는 마지막까지 분리해 두고 학습 데이터만 모델 선택에 사용합니다.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    print(f"\nTraining rows: {len(X_train)}, evaluation rows: {len(X_test)}")
    print("Cross-validation: 5 folds (training data only)")

    # 서로 다른 회귀 알고리즘을 같은 전처리와 같은 교차검증 조건에서 비교합니다.
    estimators = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }
    pipelines = {
        name: build_pipeline(estimator) for name, estimator in estimators.items()
    }

    comparison_rows = []
    baseline_scores = {}
    for model_name, pipeline in pipelines.items():
        fold_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring="r2",
            n_jobs=1,
        )
        mean_score = float(fold_scores.mean())
        standard_deviation = float(fold_scores.std())
        baseline_scores[model_name] = (mean_score, standard_deviation)
        comparison_rows.append(
            {
                "model": model_name,
                "cv_r2_mean": mean_score,
                "cv_r2_std": standard_deviation,
                "model_type": "baseline",
            }
        )
        print(
            f"{model_name}: CV R2 = {mean_score:.4f} "
            f"(std = {standard_deviation:.4f})"
        )

    # 기본 모델 중 교차검증 점수가 가장 높은 모델 하나만 GridSearchCV로 튜닝합니다.
    best_baseline_name = max(
        baseline_scores,
        key=lambda name: baseline_scores[name][0],
    )
    print(f"\nTuning model selected by CV: {best_baseline_name}")
    search = GridSearchCV(
        estimator=pipelines[best_baseline_name],
        param_grid=get_parameter_grid(best_baseline_name),
        scoring="r2",
        cv=cross_validation,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    tuned_cv_mean = float(search.best_score_)
    tuned_cv_std = float(
        search.cv_results_["std_test_score"][search.best_index_]
    )
    tuned_name = f"{best_baseline_name} (tuned)"
    comparison_rows.append(
        {
            "model": tuned_name,
            "cv_r2_mean": tuned_cv_mean,
            "cv_r2_std": tuned_cv_std,
            "model_type": "tuned",
        }
    )
    print(f"Best parameters: {search.best_params_}")
    print(f"Tuned CV R2: {tuned_cv_mean:.4f} (std = {tuned_cv_std:.4f})")

    # 최종 모델은 독립 평가 데이터가 아닌 교차검증 점수만 비교해 선택합니다.
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "cv_r2_mean",
        ascending=False,
    )
    selected_name = str(comparison.iloc[0]["model"])
    selected_cv_mean = float(comparison.iloc[0]["cv_r2_mean"])
    selected_cv_std = float(comparison.iloc[0]["cv_r2_std"])
    if selected_name == tuned_name:
        final_model = search.best_estimator_
    else:
        baseline_name = selected_name
        final_model = clone(pipelines[baseline_name])
        final_model.fit(X_train, y_train)
    print(f"\nFinal model selected by CV: {selected_name}")

    # 선택된 모델을 한 번만 독립 평가 데이터에 적용해 회귀 지표를 계산합니다.
    predictions = final_model.predict(X_test)
    test_r2 = float(r2_score(y_test, predictions))
    test_mae = float(mean_absolute_error(y_test, predictions))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    print("\n[Independent evaluation results]")
    print(f"R2:   {test_r2:.4f}")
    print(f"MAE:  {test_mae:.2f}")
    print(f"RMSE: {test_rmse:.2f}")
    if test_r2 >= 0.8:
        print("R2 goal (>= 0.8): achieved")
    else:
        print("R2 goal (>= 0.8): not achieved")

    # 비교표와 최종 평가 지표, 실제값과 예측값을 CSV로 저장합니다.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    evaluation = pd.DataFrame(
        [
            {
                "model": selected_name,
                "cv_r2_mean": selected_cv_mean,
                "cv_r2_std": selected_cv_std,
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
                "train_rows": len(X_train),
                "evaluation_rows": len(X_test),
                "best_parameters": json.dumps(search.best_params_),
            }
        ]
    )
    evaluation.to_csv(
        RESULTS_DIR / "evaluation_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test_predictions = pd.DataFrame(
        {
            "Date": data.loc[X_test.index, "Date"].dt.strftime("%d/%m/%Y"),
            "Hour": X_test["Hour"],
            "Actual Rented Bike Count": y_test,
            "Predicted Rented Bike Count": predictions,
        },
        index=X_test.index,
    ).sort_index()
    test_predictions.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 모델별 교차검증 R2를 막대그래프로 비교합니다.
    plot_data = comparison.sort_values("cv_r2_mean", ascending=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(plot_data["model"], plot_data["cv_r2_mean"], color="steelblue")
    axis.set_title("Regression Model Comparison (5-Fold CV)")
    axis.set_xlabel("Mean Cross-Validation R2")
    axis.set_ylabel("Model")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "model_comparison.png", dpi=300)
    plt.close(figure)

    # 실제 대여량과 예측 대여량을 산점도로 비교하고 완벽한 예측 기준선을 표시합니다.
    figure, axis = plt.subplots(figsize=(8, 8))
    axis.scatter(y_test, predictions, alpha=0.5)
    lower_bound = float(min(y_test.min(), predictions.min()))
    upper_bound = float(max(y_test.max(), predictions.max()))
    axis.plot(
        [lower_bound, upper_bound],
        [lower_bound, upper_bound],
        color="red",
        linestyle="--",
        label="Perfect prediction",
    )
    axis.set_title("Actual vs. Predicted Bike Rentals")
    axis.set_xlabel("Actual Rented Bike Count")
    axis.set_ylabel("Predicted Rented Bike Count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close(figure)

    # 전처리 단계와 선택된 회귀 모델을 포함한 파이프라인을 저장합니다.
    joblib.dump(final_model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"CSV results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(
        "\nNote: target-hour observed weather is used as a proxy for forecast "
        "inputs; forecast errors are not included, so real-world performance "
        "may be lower."
    )


if __name__ == "__main__":
    main()
