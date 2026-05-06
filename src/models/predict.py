import numpy as np


def predict(model, X):
    """
    Генерирует предсказания модели и возвращает их в исходном масштабе цен 
    (выполняет обратное логарифмирование с помощью expm1).
    
    Parameters:
    -----------
    model : estimator
        Обученная модель или Pipeline.
    X : pandas.DataFrame
        Входные данные для предсказания.
        
    Returns:
    --------
    numpy.ndarray
        Предсказанные значения (цены недвижимости в долларах).
    """
    return np.expm1(model.predict(X))