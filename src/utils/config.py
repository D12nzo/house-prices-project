from pathlib import Path

# Вычисляем путь к корню проекта, поднявшись на два уровня вверх (src/utils/ -> src/ -> проект/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RANDOM_STATE = 42
N_FOLDS = 5
TARGET = "SalePrice"

PATHS = {
    "train":      PROJECT_ROOT / "data" / "raw" / "train.csv",
    "test":       PROJECT_ROOT / "data" / "raw" / "test.csv",
    "submission": PROJECT_ROOT / "models" / "outputs" / "submissions" / "submission.csv",
    "metrics":    PROJECT_ROOT / "models" / "outputs" / "metrics" / "cv_results.json",
}

# Порядковые признаки, требующие кодирования
ORD_COLS = [
    'ExterQual', 'ExterCond', 'HeatingQC', 'KitchenQual',
    'FireplaceQu', 'GarageQual', 'GarageCond', 'BsmtQual', 'BsmtCond'
]

# Уровни качества от худшего к лучшему
ORD_LEVELS = ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex']