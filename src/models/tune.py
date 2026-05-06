import json
import numpy as np
import optuna
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from src.utils.config import N_FOLDS, RANDOM_STATE

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_xgb(preprocessor, X, y, n_trials=50):
    """
    Выполняет оптимизацию гиперпараметров для XGBRegressor с помощью Optuna.
    
    Parameters:
    -----------
    preprocessor : sklearn.compose.ColumnTransformer
        Пайплайн предобработки данных.
    X : pandas.DataFrame
        Матрица признаков.
    y : pandas.Series
        Целевая переменная.
    n_trials : int, default=50
        Количество итераций поиска.
        
    Returns:
    --------
    dict
        Лучшие гиперпараметры для XGBoost.
    """
    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 7),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", XGBRegressor(**params, random_state=RANDOM_STATE, verbosity=0))
        ])
        scores = -cross_val_score(pipe, X, y, cv=N_FOLDS,
                                  scoring="neg_root_mean_squared_error")
        return scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"XGB best RMSE: {study.best_value:.5f}")
    return study.best_params


def tune_cat(preprocessor, X, y, n_trials=50):
    """
    Выполняет оптимизацию гиперпараметров для CatBoostRegressor с помощью Optuna.
    
    Parameters:
    -----------
    preprocessor : sklearn.compose.ColumnTransformer
        Пайплайн предобработки данных.
    X : pandas.DataFrame
        Матрица признаков.
    y : pandas.Series
        Целевая переменная.
    n_trials : int, default=50
        Количество итераций поиска.
        
    Returns:
    --------
    dict
        Лучшие гиперпараметры для CatBoost.
    """
    def objective(trial):
        params = {
            "iterations":    trial.suggest_int("iterations", 300, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "depth":         trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", CatBoostRegressor(**params, random_state=RANDOM_STATE, verbose=False))
        ])
        scores = -cross_val_score(pipe, X, y, cv=N_FOLDS,
                                  scoring="neg_root_mean_squared_error")
        return scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"CatBoost best RMSE: {study.best_value:.5f}")
    return study.best_params


def save_best_params(xgb_params, cat_params, path=None):
    """
    Сохраняет подобранные гиперпараметры в формате JSON в папку проекта.
    """
    # Автоматически определяем корень проекта (house-prices)
    project_root = Path(__file__).resolve().parents[2]
    
    # Жестко задаем путь относительно корня проекта
    file_path = project_root / "models" / "outputs" / "metrics" / "best_params.json"
    
    # Создаем все родительские папки, если их не существует
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, "w") as f:
        json.dump({"xgb": xgb_params, "cat": cat_params}, f, indent=2)
        
    print(f"Params saved → {file_path}")