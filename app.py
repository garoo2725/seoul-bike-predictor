from datetime import date, datetime
import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.pipeline import Pipeline


# 이 파일 위치에서 학습이 끝난 파이프라인을 불러옵니다.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
FIGURES_DIR = PROJECT_DIR / "figures"

# 학습할 때 사용한 열 이름과 순서를 그대로 유지합니다.
FEATURE_COLUMNS = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "Hour",
    "DayOfWeek",
    "Month",
    "Seasons",
    "Holiday",
    "Functioning Day",
]

# 데이터셋의 월별 계절 라벨을 확인해 같은 기준으로 사용합니다.
SEASON_BY_MONTH = {
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
    12: "Winter",
}

# 자주 입력할 수 있는 날씨 값은 학습 데이터의 중앙값을 기본값으로 제공합니다.
WEATHER_DEFAULTS = {
    "Temperature(°C)": 13.7,
    "Humidity(%)": 57.0,
    "Wind speed (m/s)": 1.5,
    "Visibility (10m)": 1698.0,
    "Dew point temperature(°C)": 5.1,
    "Solar Radiation (MJ/m2)": 0.01,
    "Rainfall(mm)": 0.0,
    "Snowfall (cm)": 0.0,
}


def ask_date(default_date: date) -> date:
    """YYYY-MM-DD 날짜를 입력받고 올바른 날짜인지 확인합니다."""
    while True:
        value = input(
            f"날짜 (YYYY-MM-DD, 기본값 {default_date.isoformat()}): "
        ).strip()
        if not value:
            return default_date

        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            print("날짜 형식이 올바르지 않습니다. 예: 2026-03-15")


def ask_integer(
    label: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """정수 입력을 받고 지정한 범위를 벗어나면 다시 입력받습니다."""
    while True:
        value = input(
            f"{label} ({minimum}~{maximum}, 기본값 {default}): "
        ).strip()
        if not value:
            return default

        try:
            number = int(value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue

        if minimum <= number <= maximum:
            return number
        print(f"{minimum}부터 {maximum} 사이의 값을 입력해 주세요.")


def ask_number(
    label: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    """실수 입력을 받고 숫자와 범위가 올바른지 확인합니다."""
    while True:
        value = input(
            f"{label} ({minimum:g}~{maximum:g}, 기본값 {default:g}): "
        ).strip()
        if not value:
            return default

        try:
            number = float(value)
        except ValueError:
            print("숫자로 입력해 주세요. 소수점은 마침표(.)를 사용합니다.")
            continue

        if not math.isfinite(number):
            print("유한한 숫자를 입력해 주세요.")
            continue
        if minimum <= number <= maximum:
            return number
        print(f"{minimum:g}부터 {maximum:g} 사이의 값을 입력해 주세요.")


def ask_choice(
    label: str,
    choices: dict[str, str],
    default_key: str,
) -> str:
    """번호 선택을 받아 학습 데이터의 범주형 값으로 바꿉니다."""
    options = " / ".join(
        f"{key}: {description}" for key, description in choices.items()
    )
    while True:
        value = input(
            f"{label} ({options}, 기본값 {default_key}): "
        ).strip()
        if not value:
            value = default_key
        if value in choices:
            return choices[value]
        print("목록에 있는 번호를 입력해 주세요.")


def get_weather_inputs() -> dict[str, float]:
    """단위와 허용 범위를 안내하며 날씨 입력을 순서대로 받습니다."""
    print("\n날씨 정보 (입력을 비우면 괄호 안의 기본값을 사용합니다.)")
    return {
        "Temperature(°C)": ask_number(
            "기온(°C)", WEATHER_DEFAULTS["Temperature(°C)"], -30, 50
        ),
        "Humidity(%)": ask_number(
            "습도(%)", WEATHER_DEFAULTS["Humidity(%)"], 0, 100
        ),
        "Wind speed (m/s)": ask_number(
            "풍속(m/s)", WEATHER_DEFAULTS["Wind speed (m/s)"], 0, 60
        ),
        "Visibility (10m)": ask_number(
            "가시거리(10m 단위, 2000은 20km)",
            WEATHER_DEFAULTS["Visibility (10m)"],
            0,
            2000,
        ),
        "Dew point temperature(°C)": ask_number(
            "이슬점 온도(°C)",
            WEATHER_DEFAULTS["Dew point temperature(°C)"],
            -50,
            50,
        ),
        "Solar Radiation (MJ/m2)": ask_number(
            "일사량(MJ/m²)",
            WEATHER_DEFAULTS["Solar Radiation (MJ/m2)"],
            0,
            10,
        ),
        "Rainfall(mm)": ask_number(
            "강수량(mm)", WEATHER_DEFAULTS["Rainfall(mm)"], 0, 500
        ),
        "Snowfall (cm)": ask_number(
            "적설량(cm)", WEATHER_DEFAULTS["Snowfall (cm)"], 0, 100
        ),
    }


def ask_service_conditions() -> tuple[str, str]:
    """공휴일 여부와 자전거 서비스 운영 여부를 입력받습니다."""
    holiday = ask_choice(
        "공휴일 여부",
        {"1": "No Holiday", "2": "Holiday"},
        "1",
    )
    functioning_day = ask_choice(
        "자전거 대여 서비스 운영 여부",
        {"1": "Yes", "2": "No"},
        "1",
    )
    return holiday, functioning_day


def build_prediction_frame(
    selected_date: date,
    hours: list[int],
    weather: dict[str, float],
    holiday: str,
    functioning_day: str,
) -> pd.DataFrame:
    """날짜와 조건을 모델이 학습한 열 이름 및 순서로 변환합니다."""
    rows = []
    for hour in hours:
        # 날짜에서 요일, 월, 계절을 계산하고 한 시간의 입력 행을 만듭니다.
        rows.append(
            {
                **weather,
                "Hour": hour,
                "DayOfWeek": selected_date.weekday(),
                "Month": selected_date.month,
                "Seasons": SEASON_BY_MONTH[selected_date.month],
                "Holiday": holiday,
                "Functioning Day": functioning_day,
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def predict_hourly_rentals(model: Pipeline) -> None:
    """사용자 입력을 학습 스키마로 만들어 시간당 대여량을 예측합니다."""
    print("\n시간당 대여량 예측을 시작합니다.")
    print("날씨 값은 예측하려는 시간대의 예보를 입력해 주세요.")

    # 날짜는 오늘을 기본값으로 하고, 시간은 대표적인 낮 시간으로 안내합니다.
    selected_date = ask_date(date.today())
    hour = ask_integer("시간(시)", 12, 0, 23)
    weather = get_weather_inputs()

    # 번호 선택 결과를 학습 때 사용한 범주형 문자열로 변환합니다.
    holiday, functioning_day = ask_service_conditions()
    input_data = build_prediction_frame(
        selected_date,
        [hour],
        weather,
        holiday,
        functioning_day,
    )

    # 예측 결과가 음수이면 물리적으로 가능한 최솟값인 0으로 바꿉니다.
    prediction = float(model.predict(input_data)[0])
    rental_count = max(0, int(round(prediction)))

    print(f"\n예측 날짜와 시간: {selected_date.isoformat()} {hour:02d}:00")
    print(f"자동 산출 계절: {SEASON_BY_MONTH[selected_date.month]}")
    print(f"예상 시간당 대여량: 약 {rental_count:,}건")
    print(
        "안내: 이 값은 서울시 전체의 시간당 예상 대여 건수이며, "
        "개별 대여소의 잔여 자전거 수가 아닙니다."
    )


def compare_hourly_demand(model: Pipeline) -> None:
    """같은 날짜와 날씨 조건으로 24시간 대여량을 비교합니다."""
    print("\n시간대별 대여 수요 비교를 시작합니다.")
    print("모든 시간대의 기상 조건이 입력한 값과 같다고 가정한 시뮬레이션입니다.")
    print("날씨 값은 예측하려는 날짜의 예보를 입력해 주세요.")

    # 날짜와 기상 조건, 운영 정보를 한 번 입력해 모든 시간대에 재사용합니다.
    selected_date = ask_date(date.today())
    weather = get_weather_inputs()
    holiday, functioning_day = ask_service_conditions()
    hours = list(range(24))
    input_data = build_prediction_frame(
        selected_date,
        hours,
        weather,
        holiday,
        functioning_day,
    )

    # 기존 학습 모델로 한 번에 24개 시간대를 예측하고 음수는 0으로 처리합니다.
    raw_predictions = model.predict(input_data)
    predictions = [
        max(0, int(round(float(value)))) for value in raw_predictions
    ]

    # 시간대별 예상 건수를 표로 보여줍니다.
    print(f"\n{selected_date.isoformat()} 시간대별 예상 대여량")
    print(f"{'시간':<10}{'예상 대여량':>14}")
    print("-" * 24)
    for hour, prediction in zip(hours, predictions):
        print(f"{hour:02d}:00{'':<5}{prediction:>9,}건")

    # 가장 높고 낮은 시간과 하루 전체 예상 대여량을 계산합니다.
    highest_hour = max(hours, key=predictions.__getitem__)
    lowest_hour = min(hours, key=predictions.__getitem__)
    print(
        f"\n예상 수요가 가장 높은 시간: {highest_hour:02d}:00 "
        f"({predictions[highest_hour]:,}건)"
    )
    print(
        f"예상 수요가 가장 낮은 시간: {lowest_hour:02d}:00 "
        f"({predictions[lowest_hour]:,}건)"
    )
    print(f"일일 예상 총 대여량: {sum(predictions):,}건")
    print(
        "안내: 예측값은 서울시 전체의 예상 대여 건수이며, 실제 혼잡도나 "
        "개별 대여소의 자전거 잔여량을 의미하지 않습니다."
    )

    # 시간대별 값을 선 그래프로 그리고 최대·최소 수요 지점을 표시합니다.
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.plot(hours, predictions, marker="o", color="steelblue")
    axis.scatter(
        highest_hour,
        predictions[highest_hour],
        color="red",
        zorder=3,
        label="Highest demand",
    )
    axis.scatter(
        lowest_hour,
        predictions[lowest_hour],
        color="green",
        zorder=3,
        label="Lowest demand",
    )
    axis.annotate(
        f"Highest: {predictions[highest_hour]:,}",
        (highest_hour, predictions[highest_hour]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
    )
    axis.annotate(
        f"Lowest: {predictions[lowest_hour]:,}",
        (lowest_hour, predictions[lowest_hour]),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center",
    )
    axis.set_title("Predicted Hourly Bike Rental Demand")
    axis.set_xlabel("Hour")
    axis.set_ylabel("Predicted Rented Bike Count")
    axis.set_xticks(hours)
    axis.legend()
    figure.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    graph_path = FIGURES_DIR / "hourly_demand_prediction.png"
    figure.savefig(graph_path, dpi=300)
    plt.close(figure)
    print(f"\n시간대별 예측 그래프를 저장했습니다: {graph_path}")


def main() -> None:
    """저장된 모델을 불러와 예측 메뉴를 실행합니다."""
    print("=" * 32)
    print(" Seoul Bike Predictor")
    print("=" * 32)
    print(
        "예측 결과는 서울시 전체 기준이며, "
        "개별 대여소의 잔여 자전거 수가 아닙니다."
    )

    # 모델 파일이 없으면 재학습하지 않고 사용자에게 위치를 안내합니다.
    if not MODEL_PATH.is_file():
        print(f"\n학습된 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        return

    # 이미 학습된 파이프라인을 불러오기만 하며 이 프로그램에서 재학습하지 않습니다.
    model = joblib.load(MODEL_PATH)
    model_columns = getattr(model, "feature_names_in_", None)
    if model_columns is None or list(model_columns) != FEATURE_COLUMNS:
        raise ValueError(
            "저장된 모델의 입력 열이 app.py의 입력 열과 일치하지 않습니다."
        )

    while True:
        print("\n메뉴")
        print("1. 시간당 대여량 예측")
        print("2. 시간대별 대여 수요 비교")
        print("0. 종료")
        selection = input("메뉴 번호를 선택하세요: ").strip()

        if selection == "1":
            predict_hourly_rentals(model)
        elif selection == "2":
            compare_hourly_demand(model)
        elif selection == "0":
            print("Seoul Bike Predictor를 종료합니다.")
            break
        else:
            print("1, 2 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()
