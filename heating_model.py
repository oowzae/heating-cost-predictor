from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeRegressor


def main():
    base_dir = Path(__file__).parent
    data = pd.read_excel(base_dir / "ENB2012_data.xlsx")

    feature_columns = [f"X{i}" for i in range(1, 9)]
    target_column = "Y1"
    required_columns = feature_columns + [target_column]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"엑셀 파일에 필요한 열이 없습니다: {missing_columns}")

    X = data[feature_columns]
    y = data[target_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_grids = {
        "LinearRegression": (
            LinearRegression(),
            {"fit_intercept": [True, False]},
        ),
        "DecisionTreeRegressor": (
            DecisionTreeRegressor(random_state=42),
            {
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "RandomForestRegressor": (
            RandomForestRegressor(random_state=42, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        ),
    }

    best_model = None
    best_score = float("-inf")
    best_model_name = None

    for model_name, (model, parameter_grid) in model_grids.items():
        search = GridSearchCV(
            model,
            parameter_grid,
            scoring="r2",
            cv=5,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        test_score = search.best_estimator_.score(X_test, y_test)
        print(f"{model_name} R2: {test_score:.4f}")

        if test_score > best_score:
            best_model = search.best_estimator_
            best_score = test_score
            best_model_name = model_name

    model_path = base_dir / "heating_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"\n최고 모델: {best_model_name} (R2: {best_score:.4f})")
    print(f"모델 저장 위치: {model_path}")


if __name__ == "__main__":
    main()
