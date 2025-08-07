import os
import pandas as pd
import numpy as np
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import roll_time_series
from tsfresh.feature_extraction.settings import EfficientFCParameters
from src.alpha101 import get_base_features, get_ocr_features, get_mutual_info_score, alpha001, alpha002, alpha003, alpha004, alpha005, alpha006, alpha007, alpha008, alpha009, alpha018, alpha029, alpha033, alpha034, alpha038, alpha046, alpha049, alpha051
from src.fin_features import extract_standard_financial_features

def load_data(base_folder: str):
    """
    Loads CSV files from subfolders, but only the file that exactly
    matches the subfolder name (e.g., subfolder=ETHUSDT => loads ETHUSDT.csv).
    """
    dfs = []
    for folder_name in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder_name)
        if not os.path.isdir(folder_path):
            continue

        expected_csv_file = os.path.join(folder_path, f"{folder_name}.csv")
        if not os.path.exists(expected_csv_file):
            continue
        df = pd.read_csv(expected_csv_file)
        df['symbol'] = folder_name
        df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}, inplace=True)
        dfs.append(df)
    dfs = pd.concat(dfs)
    dfs['date'] = pd.to_datetime(dfs['Open timestamp milliseconds'], unit='ms')
    dfs.drop('Open timestamp milliseconds', axis=1, inplace=True)
    dfs.drop(['Close time', 'Quote asset volume', 'Number of trades', 'Taker buy base asset volume', 'Taker buy quote asset volume', 'Ignore'], axis=1, inplace=True)
    # TODO Remove
    df = dfs
    df = df[df['symbol'].isin(['BTCUSDT', 'ETHUSDT'])]
    # compute for date > 2020
    dfs = df[df['date'] > '2020-01-01']
    
    dfs.set_index(['date', 'symbol'], inplace=True)
    
    dfs['returns'] = dfs.groupby(level='symbol')['close'].pct_change()
    dfs['ret_fwd'] = np.log(
        dfs.groupby(level='symbol')['close'].shift(-1) / dfs['close']
    )

    return dfs


def compute_alpha_for_df(df):
    duplicates = df.index[df.index.duplicated()]
    if len(duplicates) > 0:
        print('Duplicates:', duplicates)
    alphas = df[['returns', 'ret_fwd']].copy()
    alphas = alphas.swaplevel('date', 'symbol')
    mi,ic = {}, {}
    o, h, l, c, v, vwap, adv20, r = get_base_features(df)
    a1 = alpha001(c, r)
    score = get_mutual_info_score(alphas.ret_fwd, a1)
    for alpha in [1, 8, 9]:
        key = f'{alpha:03}'
        if alpha == 1:
            alphas[key] = alpha001(c, r)
        elif alpha == 2:
            alphas[key] = alpha002(o, c, v)
        elif alpha == 3:
            alphas[key] = alpha003(o, v)
        elif alpha == 4:
            alphas[key] = alpha004(l)
        elif alpha == 5:
            alphas[key] = alpha005(o, vwap, c)
        elif alpha == 6:
            alphas[key] = alpha006(o, v)
        elif alpha == 7:
            alphas[key] = alpha007(c, v, adv20)
        elif alpha == 8:
            alphas[key] = alpha008(o, r)
        elif alpha == 9:
            alphas[key] = alpha009(c)

    return alphas


def compute_alpha_for_ocr_df(df, included_cols = ['ret_fwd', 'returns', 'close']):
    alphas = df[included_cols].copy()
    alphas = alphas.swaplevel('date', 'symbol')
    o, c, r = get_ocr_features(df)
    # Display a progress
    for alpha in [1, 8, 9, 18, 29, 33, 34, 38, 46, 49, 51]:
    #for alpha in [1, 8, 9]:
        key = f'{alpha:03}'
        if alpha == 1:
            alphas[key] = alpha001(c, r)
        elif alpha == 8:
            alphas[key] = alpha008(o, r)
        elif alpha == 9:
            alphas[key] = alpha009(c)
        elif alpha == 18:
            alphas[key] = alpha018(o, c)
        elif alpha == 29:
            alphas[key] = alpha029(c, r)
        elif alpha == 33:
            alphas[key] = alpha033(o, c)
        elif alpha == 34:
            alphas[key] = alpha034(c, r)
        elif alpha == 38:
            alphas[key] = alpha038(o, c)
        elif alpha == 46:
            alphas[key] = alpha046(c)
        elif alpha == 49:
            alphas[key] = alpha049(c)
        elif alpha == 51:
            alphas[key] = alpha051(c)

    features = extract_standard_financial_features(df)
    features = features.swaplevel('date', 'symbol')
    cols_to_drop = [col for col in ['returns', 'ret_fwd', 'open', 'close'] if col in features.columns]
    if cols_to_drop:
        features = features.drop(columns=cols_to_drop)

    # Use join instead of concat for safer index alignment
    merged_df = alphas.join(features, how='inner')
    # print('len(df)', len(df))
    # print('len(merged_df)', len(merged_df))
    # print(merged_df.info())
    # print(merged_df)
    # print(merged_df.describe())
    # print(merged_df.index.names)
    # print(merged_df.columns)
    return merged_df



def extract_tsfresh_features(df):
    # only retain BTCUSDT and ETHUSDT
    df_reset = df.reset_index()
    cols_to_extract = ['symbol', 'date', "close", "returns"]
    # drop all columns except the ones in cols_to_extract
    df_reset = df_reset[cols_to_extract]


    rolled_features = roll_time_series(
        df_reset,
        column_id="symbol",
        column_sort="date",
        n_jobs=1,
    )
    features_to_extract_from = rolled_features[['id', 'date', 'close', 'returns']]
    df_features = extract_features(
        features_to_extract_from, 
        column_id="id", 
        column_sort="date", 
        n_jobs=1,
        default_fc_parameters=EfficientFCParameters(),
    )
    df_features.dropna(axis=1, how='all', inplace=True)
    df_features.rename(columns={"Unnamed: 0": "symbol", "Unnamed: 1": "date"}, inplace=True)
    df_features.set_index(['symbol', 'date'], inplace=True)
    return df_features


if __name__ == "__main__":
    import yaml
    import os
    from typing import Dict, Any
    def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    config= load_config()
    df = load_data(
            config['data']['start_date'], 
            config['data']['end_date'], 
            basename=os.path.basename(config['data']['data_path']),
            folder=config['data']['data_path'],
        )
    print(df.info())
    alphas = compute_alpha_for_ocr_df(df)
    # print the summary of the df, e.g. index names, columns, etc.
    print(alphas.info())
    print(alphas.head())
    print(alphas.describe())
    print(alphas.index.names)
    print(alphas.columns)
    # alphas = compute_alpha_for_df(df)
 
