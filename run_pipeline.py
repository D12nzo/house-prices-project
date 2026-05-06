import pandas as pd
import numpy as np

from src.features.build_features import add_features, fix_lot_frontage, drop_outliers
from src.data.preprocess import get_preprocessor
from src.models.train import create_model
from src.models.evaluate import evaluate_model
from src.models.predict import predict
from src.utils.config import PATHS, TARGET


def main():
    """
    Главная функция для запуска полного пайплайна:
    1. Загрузка данных.
    2. Генерация признаков и обработка пропусков/выбросов.
    3. Подготовка целевой переменной.
    4. Создание и оценка модели с помощью кросс-валидации.
    5. Генерация файла с предсказаниями для отправки (submission.csv).
    """
    train = pd.read_csv(PATHS["train"])
    test  = pd.read_csv(PATHS["test"])

    # Feature engineering
    train = add_features(train)
    test  = add_features(test)
    train = fix_lot_frontage(train)
    test  = fix_lot_frontage(test)

    # Выбросы — только на train
    train = drop_outliers(train)

    y = np.log1p(train[TARGET])
    X = train.drop([TARGET, "Id"], axis=1)

    preprocessor = get_preprocessor(X)
    model = create_model(preprocessor)

    evaluate_model(model, X, y)

    model.fit(X, y)

    X_test = test.drop(["Id"], axis=1, errors="ignore")
    preds = predict(model, X_test)

    submission = pd.DataFrame({"Id": test["Id"], "SalePrice": preds})
    submission.to_csv(PATHS["submission"], index=False)
    print("✅ submission saved!")


if __name__ == "__main__":
    main()