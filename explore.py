from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# 이 파일의 위치를 기준으로 데이터와 그래프 저장 폴더를 찾습니다.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "SeoulBikeData.csv"
FIGURES_DIR = PROJECT_DIR / "figures"


def load_data() -> pd.DataFrame:
    """여러 인코딩을 시도해 CSV 파일을 읽습니다."""
    # 데이터 파일은 UTF-8이 아닐 수 있으므로 흔히 쓰이는 인코딩을 차례로 시도합니다.
    for encoding in ("utf-8-sig", "cp1252", "cp949"):
        try:
            data = pd.read_csv(DATA_PATH, encoding=encoding)
        except UnicodeDecodeError:
            continue

        print(f"CSV encoding: {encoding}")
        return data

    raise UnicodeError(f"CSV 파일의 인코딩을 확인할 수 없습니다: {DATA_PATH}")


def main() -> None:
    # 원본 CSV를 읽기만 하며 데이터 값은 수정하지 않습니다.
    data = load_data()
    required_columns = {"Hour", "Rented Bike Count", "Temperature(°C)"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV 파일에 필요한 열이 없습니다: {sorted(missing_columns)}")

    # 데이터의 기본 구조를 확인합니다.
    print("\n[Data size]")
    print(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")
    print("\n[Column names]")
    print(data.columns.tolist())
    print("\n[Data types]")
    print(data.dtypes)
    print("\n[First 5 rows]")
    print(data.head())

    # 열별 결측치 개수와 전체 중복 행 개수를 확인합니다.
    print("\n[Missing values by column]")
    print(data.isnull().sum())
    print(f"Total missing values: {data.isnull().sum().sum()}")
    print(f"Duplicate rows: {data.duplicated().sum()}")

    # 숫자형과 범주형 열의 기초 통계량을 함께 출력합니다.
    print("\n[Descriptive statistics]")
    print(data.describe(include="all"))

    # 그래프를 저장할 폴더가 없으면 새로 만듭니다.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 시간대별 평균 대여량을 계산해 선 그래프로 저장합니다.
    hourly_average = data.groupby("Hour")["Rented Bike Count"].mean().sort_index()
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(hourly_average.index, hourly_average.values, marker="o")
    axis.set_title("Average Bike Rentals by Hour")
    axis.set_xlabel("Hour")
    axis.set_ylabel("Average Rented Bike Count")
    axis.set_xticks(hourly_average.index)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "hourly_average_rentals.png", dpi=300)
    plt.close(figure)

    # 기온과 대여량의 관계를 산점도로 저장합니다.
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=data,
        x="Temperature(°C)",
        y="Rented Bike Count",
        alpha=0.5,
        ax=axis,
    )
    axis.set_title("Temperature and Bike Rentals")
    axis.set_xlabel("Temperature (°C)")
    axis.set_ylabel("Rented Bike Count")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "temperature_vs_rentals.png", dpi=300)
    plt.close(figure)

    # numpy 자료형 기준으로 수치형 열만 골라 상관관계 히트맵을 만듭니다.
    numeric_data = data.select_dtypes(include=[np.number])
    correlation = numeric_data.corr()
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=axis,
    )
    axis.set_title("Correlation Heatmap of Numeric Variables")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "numeric_correlation_heatmap.png", dpi=300)
    plt.close(figure)

    print(f"\nFigures saved in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
