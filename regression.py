import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score


class RegressionTrainer:
    TARGET = "Stem_Height_Change"
    DROP_COLS = ["Unnamed: 0", "Sensor_ID", "Growth_Milestone", TARGET]

    DEFAULT_MODELS = {
        "LinearRegression (brak regularyzacji)": LinearRegression(),
        "Ridge (regularyzacja L2, alpha=1.0)":    Ridge(alpha=1.0),
        "Lasso (regularyzacja L1, alpha=0.1)":    Lasso(alpha=0.1, max_iter=10_000),
        "RandomForest (model nieliniowy)":         RandomForestRegressor(n_estimators=200, random_state=41),
    }

    def __init__(self, csv_path, models=None, test_size=0.2, random_state=41):
        self.csv_path = csv_path
        self.models = models or self.DEFAULT_MODELS
        self.test_size = test_size
        self.random_state = random_state
        self.results = []

    def _load_and_split(self):
        df = pd.read_csv(self.csv_path)
        X = df.drop(columns=self.DROP_COLS)
        y = df[self.TARGET]
        cat_cols = X.select_dtypes(include="object").columns.tolist()
        num_cols = X.select_dtypes(exclude="object").columns.tolist()
        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return preprocessor, X_train, X_test, y_train, y_test

    def train_and_evaluate(self):
        preprocessor, X_train, X_test, y_train, y_test = self._load_and_split()
        self.results = []
        for name, model in self.models.items():
            # scalanie i kodowanie w pipeline
            pipe = Pipeline([("prep", preprocessor), ("model", model)])
            # ocena krzyżowa (cross-validation) na zbiorze treningowym
            # kod uczy się 4 cześciach danych, a 1 część służy do testowania
            # powtarzam 5 razy, każdorazowo z inną częścią testową
            cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
            # trenowanie modelu na całym zbiorze treningowym
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            # ocena na zbiorze testowym
            test_mse = mean_squared_error(y_test, y_pred)
            test_r2 = r2_score(y_test, y_pred)
            # dodanie wyników do listy wyników
            self.results.append({
                "name": name,
                "cv_r2_mean": cv_r2.mean(),
                "cv_r2_std": cv_r2.std(),
                "test_mse": test_mse,
                "test_r2": test_r2,
            })
        return self.results


class ResultsPrinter:
    def print_table(self, results):
        print(f"{'Model':<45} {'CV R2 (mean+/-std)':>20}  {'Test MSE':>12}  {'Test R2':>10}")
        print("-" * 95)
        for r in results:
            print(
                f"{r['name']:<45} "
                f"{r['cv_r2_mean']:>+.4f} +/- {r['cv_r2_std']:.4f}  "
                f"{r['test_mse']:>12.4f}  "
                f"{r['test_r2']:>10.4f}"
            )
