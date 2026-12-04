from datetime import date, datetime
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


# 이 파일 위치에서 학습이 끝난 파이프라인을 불러옵니다.
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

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


def predict_hourly_rentals(model: Pipeline) -> None:
    """사용자 입력을 학습 스키마로 만들어 시간당 대여량을 예측합니다."""
    print("\n시간당 대여량 예측을 시작합니다.")
    print("날씨 값은 예측하려는 시간대의 예보를 입력해 주세요.")

    # 날짜는 오늘을 기본값으로 하고, 시간은 대표적인 낮 시간으로 안내합니다.
    selected_date = ask_date(date.today())
    hour = ask_integer("시간(시)", 12, 0, 23)
    weather = get_weather_inputs()

    # 번호 선택 결과를 학습 때 사용한 범주형 문자열로 변환합니다.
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

    # 학습 데이터 기준으로 월, 요일, 계절을 날짜에서 자동으로 계산합니다.
    input_row = {
        **weather,
        "Hour": hour,
        "DayOfWeek": selected_date.weekday(),
        "Month": selected_date.month,
        "Seasons": SEASON_BY_MONTH[selected_date.month],
        "Holiday": holiday,
        "Functioning Day": functioning_day,
    }
    input_data = pd.DataFrame([input_row], columns=FEATURE_COLUMNS)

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
        print("0. 종료")
        selection = input("메뉴 번호를 선택하세요: ").strip()

        if selection == "1":
            predict_hourly_rentals(model)
        elif selection == "0":
            print("Seoul Bike Predictor를 종료합니다.")
            break
        else:
            print("1 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()
