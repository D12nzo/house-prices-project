import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error

N_FOLDS = 5 # Количество фолдов для кросс-валидации

def evaluate_model(model, X, y, save=True):
    """
    Оценивает модель с помощью кросс-валидации (RMSE), выводит результат 
    и сохраняет метрики в формате JSON.
    
    Parameters:
    -----------
    model : estimator
        Модель или Pipeline для оценки.
    X : pandas.DataFrame
        Матрица признаков.
    y : pandas.Series
        Целевая переменная (логарифмированная).
    save : bool, default=True
        Флаг сохранения результатов в файл.
        
    Returns:
    --------
    dict
        Словарь с метриками (среднее значение, стандартное отклонение и фолды).
    """
    # Считаем оценки через кросс-валидацию
    scores = -cross_val_score(
        model, X, y, cv=N_FOLDS,
        scoring="neg_root_mean_squared_error"
    )

    result = {
        "rmse_mean": round(float(scores.mean()), 5),
        "rmse_std":  round(float(scores.std()), 5),
        "folds":     [round(float(s), 5) for s in scores]
    }

    print(f"CV RMSE: {result['rmse_mean']:.5f} ± {result['rmse_std']:.5f}")

    if save:
        project_root = Path(".").resolve()
        if project_root.name in ["notebooks", "src"]:
            project_root = project_root.parent
            
        metrics_path = project_root / "models" / "outputs" / "metrics" / "cv_results.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Сохраняем в файл
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
            
        print(f"Метрики сохранены в: {metrics_path}")

    return result


def full_report(model, X, y):
    """
    Подготавливает подробный отчёт после финального обучения: 
    вычисляет MAE и R² в исходных (не логарифмированных) ценах.
    
    Parameters:
    -----------
    model : estimator
        Обученная модель или Pipeline.
    X : pandas.DataFrame
        Матрица признаков.
    y : pandas.Series
        Целевая переменная (логарифмированная).
        
    Returns:
    --------
    tuple of numpy.ndarray
        Массивы реальных и предсказанных значений.
    """
    y_pred_log = cross_val_predict(model, X, y, cv=N_FOLDS)
    y_real     = np.expm1(y)
    y_pred     = np.expm1(y_pred_log)

    mae = mean_absolute_error(y_real, y_pred)
    r2  = r2_score(y_real, y_pred)

    print(f"MAE:  {mae:,.0f} $")
    print(f"R²:   {r2:.4f}")
    
    return y_real, y_pred