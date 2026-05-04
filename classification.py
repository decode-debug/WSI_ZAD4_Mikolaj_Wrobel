import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report


class ClassificationTrainer:
    TARGET = "Growth_Milestone"
    DROP_COLS = ["Unnamed: 0", "Sensor_ID", TARGET]

    DEFAULT_MODELS = {
        "DecisionTree (pojedyncze drzewo)":        DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=41),
        "RandomForest (komitet drzew, n=200)":     RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=5, random_state=41),
        "SVM (maszyna wektorów nośnych)":          SVC(kernel="rbf", C=10, gamma="auto", random_state=41),
    }

    def __init__(self, csv_path, models=None, test_size=0.3, random_state=41):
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
            cv_acc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
            # trenowanie modelu na całym zbiorze treningowym
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            # ocena na zbiorze testowym
            accuracy = accuracy_score(y_test, y_pred)
            # dodanie wyników do listy wyników
            self.results.append({
                "name": name,
                "cv_acc_mean": cv_acc.mean(),
                "cv_acc_std": cv_acc.std(),
                "test_accuracy": accuracy,
                # raport klasyfikacji zawiera precyzję, recall,
                # f1-score dla każdej klasy oraz ogólną dokładność
                "report": classification_report(y_test, y_pred),
            })
        return self.results


class ClassificationPrinter:
    def print_table(self, results):
        print(f"{'Model':<45} {'CV Accuracy (mean±std)':>24}  {'Test Accuracy':>14}")
        print("-" * 90)
        for r in results:
            print(
                f"{r['name']:<45} "
                f"{r['cv_acc_mean']:>.4f} ± {r['cv_acc_std']:.4f}  "
                f"{r['test_accuracy']:>14.4f}"
            )

    def print_reports(self, results):
        for r in results:
            print(f"\n=== {r['name']} ===")
            print(r["report"])
