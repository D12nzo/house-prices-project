# src/utils/config.py

RANDOM_STATE = 42
N_FOLDS = 5
TARGET = "SalePrice"

PATHS = {
    "train":      "data/raw/train.csv",
    "test":       "data/raw/test.csv",
    "submission": "models/outputs/submissions/submission.csv",
    "metrics":    "models/outputs/metrics/cv_results.json",
}

# Порядковые признаки, требующие кодирования
ORD_COLS = [
    'ExterQual', 'ExterCond', 'HeatingQC', 'KitchenQual',
    'FireplaceQu', 'GarageQual', 'GarageCond', 'BsmtQual', 'BsmtCond'
]

# Уровни качества от худшего к лучшему
ORD_LEVELS = ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex']