# WSI – Ćwiczenie 4: Regresja i Klasyfikacja

Projekt realizuje zadania regresji i klasyfikacji na zbiorze danych `plants_modified.csv`.

## Struktura projektu

| Plik | Opis |
|---|---|
| `plants_modified.csv` | Surowy zbiór danych |
| `cleaned_plants.csv` | Zbiór po czyszczeniu (generowany automatycznie) |
| `data_parser.py` | Parsowanie, walidacja i usuwanie outlierów (IQR) |
| `regression.py` | Trening i ewaluacja modeli regresji |
| `classification.py` | Trening i ewaluacja modeli klasyfikacji |
| `main.py` | Punkt wejścia – uruchamia cały pipeline |
| `analysis.ipynb` | Notebook z eksploracyjną analizą danych (EDA) i wizualizacjami |

## Modele

**Regresja** (zmienna docelowa: `Stem_Height_Change`):
- `LinearRegression` – regresja liniowa bez regularyzacji
- `Ridge` – regularyzacja L2 (alpha=1.0)
- `Lasso` – regularyzacja L1 (alpha=0.1)
- `RandomForestRegressor` – model nieliniowy (n=200)

**Klasyfikacja** (zmienna docelowa: `Growth_Milestone`):
- `DecisionTreeClassifier` – pojedyncze drzewo decyzyjne
- `RandomForestClassifier` – komitet drzew (n=200)
- `SVC` – maszyna wektorów nośnych (kernel RBF)

## Instalacja zależności

```bash
pip install -r requirements.txt
```

## Uruchomienie

```bash
python main.py
```

Notebook z analizą można otworzyć w Jupyter Lab/Notebook lub VS Code:

```bash
jupyter notebook analysis.ipynb
```
