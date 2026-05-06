from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.utils.config import ORD_COLS, ORD_LEVELS


def get_preprocessor(X):
    """
    Создает ColumnTransformer для предобработки числовых, 
    категориальных и порядковых признаков.
    
    Parameters:
    -----------
    X : pandas.DataFrame
        Входной набор данных для обучения.
        
    Returns:
    --------
    sklearn.compose.ColumnTransformer
        Пайплайн предобработки данных.
    """
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    num_cols = [c for c in num_cols if c not in ORD_COLS]

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ORD_COLS]

    return ColumnTransformer(
        transformers=[
            ('ord', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
                ('encoder', OrdinalEncoder(
                    categories=[ORD_LEVELS] * len(ORD_COLS),
                    handle_unknown='use_encoded_value',
                    unknown_value=-1
                ))
            ]), ORD_COLS),

            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median'))
            ]), num_cols),

            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), cat_cols)
        ]
    )