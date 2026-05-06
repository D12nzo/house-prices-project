import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Генерирует новые признаки на основе существующих 
    (площади, возраст дома, количество санузлов, бинарные флаги).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Исходный датасет.
        
    Returns:
    --------
    pandas.DataFrame
        Датасет с добавленными признаками.
    """
    df = df.copy()

    # TotalSF — итоговый вариант (подвал + 1й + 2й этаж)
    df['TotalSF'] = (
        df.get('TotalBsmtSF', 0)
        + df.get('1stFlrSF', 0)
        + df.get('2ndFlrSF', 0)
    )

    # Проверка перед вычислением возраста
    if 'YrSold' in df.columns and 'YearBuilt' in df.columns:
        df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    else:
        df['HouseAge'] = 0

    if 'YrSold' in df.columns and 'YearRemodAdd' in df.columns:
        df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
    else:
        df['RemodAge'] = 0

    if 'YearBuilt' in df.columns and 'YrSold' in df.columns:
        df['IsNew'] = (df['YearBuilt'] == df['YrSold']).astype(int)
    else:
        df['IsNew'] = 0

    # Суммарное кол-во санузлов
    df['TotalBaths'] = (
        df.get('FullBath', 0)
        + df.get('HalfBath', 0) * 0.5
        + df.get('BsmtFullBath', 0)
        + df.get('BsmtHalfBath', 0) * 0.5
    )

    # Бинарные флаги
    df['HasPool']      = (df.get('PoolArea', 0) > 0).astype(int)
    df['HasGarage']    = (df.get('GarageArea', 0) > 0).astype(int)
    df['HasFireplace'] = (df.get('Fireplaces', 0) > 0).astype(int)
    df['HasBasement']  = (df.get('TotalBsmtSF', 0) > 0).astype(int)

    return df


def fix_lot_frontage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Заполняет пропуски в LotFrontage медианным значением по Neighborhood.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Исходный датасет.
        
    Returns:
    --------
    pandas.DataFrame
        Датасет с заполненными пропусками.
    """
    df = df.copy()
    if 'LotFrontage' in df.columns and 'Neighborhood' in df.columns:
        df['LotFrontage'] = df['LotFrontage'].fillna(
            df.groupby('Neighborhood')['LotFrontage'].transform('median')
        )
    elif 'LotFrontage' in df.columns:
        df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())
    return df


def drop_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет известные выбросы из House Prices датасета (GrLivArea > 4000 & SalePrice < 200000).
    Безопасно пропускает строки, если отсутствует SalePrice (например, в test.csv).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Исходный датасет.
        
    Returns:
    --------
    pandas.DataFrame
        Датасет без выбросов.
    """
    df = df.copy()
    if 'SalePrice' not in df.columns:
        return df
    
    mask = ~((df['GrLivArea'] > 4000) & (df['SalePrice'] < 200000))
    return df[mask].reset_index(drop=True)