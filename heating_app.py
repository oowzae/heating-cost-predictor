from pathlib import Path
import math

import joblib
import pandas as pd


FEATURES = [
    ("X1", "상대적 건물 밀집도"),
    ("X2", "건물 표면적"),
    ("X3", "벽 면적"),
    ("X4", "지붕 면적"),
    ("X5", "건물 높이"),
    ("X6", "건물 방향"),
    ("X7", "유리창 면적"),
    ("X8", "유리창 면적 분포"),
]


def predict_heating_load():
    model_path = Path(__file__).parent / "heating_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {model_path}\n"
            "먼저 heating_model.py를 실행해 모델을 생성하세요."
        )

    model = joblib.load(model_path)
    values = []
    for feature, description in FEATURES:
        while True:
            raw_value = input(f"{feature} ({description}) 값을 입력하세요: ")
            try:
                values.append(float(raw_value))
                break
            except ValueError:
                print("숫자로 입력해 주세요.")

    input_data = pd.DataFrame(
        [values],
        columns=[feature for feature, _ in FEATURES],
    )
    prediction = model.predict(input_data)[0]
    print(f"\n예측 난방 부하 (Y1): {prediction:.2f}")
    return float(prediction)


def read_float(prompt, allow_zero=False):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
            requirement = "0 이상" if allow_zero else "0보다 큰"
            print(f"{requirement} 숫자를 입력해 주세요.")
            continue
        return value


def calculate_heating_cost():
    heating_load = predict_heating_load()
    area = read_float("집 면적(m²)을 입력하세요: ")
    energy_price = read_float(
        "에너지 단가(원/kWh)를 입력하세요: ",
        allow_zero=True,
    )

    annual_energy = heating_load * area
    annual_cost = annual_energy * energy_price
    monthly_cost = annual_cost / 12

    print(f"\n예측 난방 부하: {heating_load:.2f} kWh/m²")
    print(f"연간 예상 난방 에너지: {annual_energy:.2f} kWh")
    print(f"연간 예상 난방비: {annual_cost:,.2f}원")
    print(f"월평균 예상 난방비: {monthly_cost:,.2f}원")


def compare_window_sizes():
    model_path = Path(__file__).parent / "heating_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {model_path}\n"
            "먼저 heating_model.py를 실행해 모델을 생성하세요."
        )

    model = joblib.load(model_path)
    values = []
    for feature, description in FEATURES:
        while True:
            raw_value = input(f"{feature} ({description}) 값을 입력하세요: ")
            try:
                values.append(float(raw_value))
                break
            except ValueError:
                print("숫자로 입력해 주세요.")

    area = read_float("집 면적(m²)을 입력하세요: ")
    energy_price = read_float(
        "에너지 단가(원/kWh)를 입력하세요: ",
        allow_zero=True,
    )

    columns = [feature for feature, _ in FEATURES]
    current_load = float(model.predict(pd.DataFrame([values], columns=columns))[0])
    current_cost = current_load * area * energy_price
    print(f"\n현재 입력 기준 (X7={values[6]:g}):")
    print(f"난방 부하: {current_load:.2f} kWh/m²")
    print(f"연간 난방비: {current_cost:,.2f}원")
    print("\n창문 크기별 비교 (절약액이 음수면 현재보다 비용이 증가합니다)")
    print(f"{'X7':>6} | {'난방 부하 (kWh/m²)':>20} | {'연간 난방비 (원)':>20} | {'현재 대비 절약 (원)':>20}")
    print("-" * 77)

    scenarios = []
    for window_size in (0, 0.1, 0.25, 0.4):
        scenario_values = values.copy()
        scenario_values[6] = window_size
        heating_load = float(
            model.predict(pd.DataFrame([scenario_values], columns=columns))[0]
        )
        annual_cost = heating_load * area * energy_price
        savings = current_cost - annual_cost
        scenarios.append((window_size, heating_load, annual_cost, savings))
        print(
            f"{window_size:>6g} | {heating_load:>20.2f} | "
            f"{annual_cost:>20,.2f} | {savings:>+20,.2f}"
        )

    recommended = min(scenarios, key=lambda scenario: scenario[2])
    print(
        f"\n추천: X7={recommended[0]:g}일 때 연간 난방비가 "
        f"가장 낮습니다 ({recommended[2]:,.2f}원)."
    )


def main():
    while True:
        print("\n===== 난방 부하 예측 프로그램 =====")
        print("1. 기능 1: 난방 부하 예측")
        print("2. 기능 2: 난방비 계산")
        print("3. 기능 3: 창문 크기별 난방비 비교")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            predict_heating_load()
        elif choice == "2":
            calculate_heating_cost()
        elif choice == "3":
            compare_window_sizes()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 메뉴 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()
