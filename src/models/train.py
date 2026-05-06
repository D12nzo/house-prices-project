from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from src.utils.config import RANDOM_STATE


def create_model(preprocessor, xgb_params=None, cat_params=None):
    """
    Создает итоговый Pipeline, включающий блок предобработки 
    и ансамбль моделей (StackingRegressor) с мета-оценщиком Ridge.
    
    Parameters:
    -----------
    preprocessor : sklearn.compose.ColumnTransformer
        Пайплайн для предобработки числовых и категориальных признаков.
    xgb_params : dict, optional
        Гиперпараметры для XGBRegressor.
    cat_params : dict, optional
        Гиперпараметры для CatBoostRegressor.
        
    Returns:
    --------
    sklearn.pipeline.Pipeline
        Итоговый Pipeline модели.
    """
    xgb_params = xgb_params or {
        "n_estimators": 500, "learning_rate": 0.05,
        "max_depth": 5, "random_state": RANDOM_STATE
    }
    cat_params = cat_params or {
        "iterations": 500, "learning_rate": 0.05,
        "depth": 5, "verbose": False, "random_state": RANDOM_STATE
    }

    xgb = XGBRegressor(**xgb_params)
    cat = CatBoostRegressor(**cat_params)
    rf  = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)

    stack = StackingRegressor(
        estimators=[('xgb', xgb), ('cat', cat), ('rf', rf)],
        final_estimator=Ridge(),
        cv=5
    )

    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', stack)
    ])