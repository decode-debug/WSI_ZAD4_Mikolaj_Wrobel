from data_parser import DataParser
from regression import RegressionTrainer, ResultsPrinter
from classification import ClassificationTrainer, ClassificationPrinter

RAW_FILE     = "plants_modified.csv"
CLEANED_FILE = "cleaned_plants.csv"

if __name__ == "__main__":
    # 1. Parsowanie i czyszczenie danych
    parser = DataParser(RAW_FILE)
    parser.parse_and_save(CLEANED_FILE)


    # 2. Trening i ewaluacja modeli
    trainer = RegressionTrainer(CLEANED_FILE)
    results = trainer.train_and_evaluate()

    # 3. Wypisanie wyników regresji
    printer = ResultsPrinter()
    printer.print_table(results)

    # 4. Klasyfikacja Growth_Milestone
    clf_trainer = ClassificationTrainer(CLEANED_FILE)
    clf_results = clf_trainer.train_and_evaluate()

    # 5. Wypisanie wyników klasyfikacji
    clf_printer = ClassificationPrinter()
    print("\n--- Klasyfikacja ---")
    clf_printer.print_table(clf_results)
    clf_printer.print_reports(clf_results)
