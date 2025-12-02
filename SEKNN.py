from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed
import time
import numpy as np
from sklearn import metrics
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns



df_2019 = pd.read_csv('c:/e/se-knn/Frank2019_clean_1.csv')
if 'Unnamed: 0' in df_2019.columns:
    df_2019.drop(['Unnamed: 0'], axis=1, inplace=True)

def data_scaler(df_2019: pd.DataFrame, target_col: str):
    X_raw = df_2019.drop(target_col, axis=1)
    y_raw = df_2019[target_col]

    # Scale the X features globally
    scaler = StandardScaler()
    X_scale_array = scaler.fit_transform(X_raw)
    X_scale = pd.DataFrame(X_scale_array, columns=X_raw.columns)
    return X_scale, y_raw

def cal_dist(X_train_space, X_test_space, X_train_Xs, X_test_Xs, ratio):
    # Distance calculation (Broadcasting)
    dist_space = np.sqrt(((X_train_space[:, :, None] - X_test_space[:, :, None].T) ** 2).sum(1))/X_train_space.shape[1]
    dist_Xs = np.sqrt(((X_train_Xs[:, :, None] - X_test_Xs[:, :, None].T) ** 2).sum(1))/X_train_Xs.shape[1]
    distance = ratio * dist_space + (1 - ratio) * dist_Xs
    return distance

def predict(y_train, X_test, distance, k):
    sorted_distance_indices = np.argsort(distance, axis=0)
    y_pred = np.zeros(X_test.shape[0])
    y_train_np = y_train.to_numpy() if isinstance(y_train, pd.Series) else y_train

    for row in range(X_test.shape[0]):
        knn_indices = sorted_distance_indices[:, row][:k]
        knn_dists = distance[knn_indices, row]

        with np.errstate(divide='ignore'):
            weights = 1.0 / knn_dists
        if np.isinf(weights).any():
            weights[np.isinf(weights)] = 1.0

        y_pred[row] = np.average(y_train_np[knn_indices], weights=weights)
    return y_pred


def input_process(X_train, X_test):
    # spatial cols
    X_train_space = X_train[['X', 'Y']].to_numpy()
    X_test_space = X_test[['X', 'Y']].to_numpy()

    # non-spatial cols
    X_train_Xs = X_train.drop(['X', 'Y'], axis=1).to_numpy()
    X_test_Xs = X_test.drop(['X', 'Y'], axis=1).to_numpy()

    if X_train_Xs.shape[1] > 20:  # do PCA if non-spatial features >20
        pca = PCA(n_components=10)
        X_train_Xs = pca.fit_transform(X_train_Xs)
        X_test_Xs = pca.transform(X_test_Xs)

    return X_train_space, X_test_space, X_train_Xs, X_test_Xs

def process_single_ratio(ratio, X_train_space, X_valid_space, X_train_Xs, X_valid_Xs, y_train, X_valid, y_valid, k_list):
    """Calculates metrics for one ratio across all K values."""
    #if ratio == 0:
    #    ratio = ratio + 0.0000001

    distance = cal_dist(X_train_space, X_valid_space, X_train_Xs, X_valid_Xs, ratio)
    ratio_results = []

    for k in k_list:
        y_pred = predict(y_train, X_valid, distance, k)
        rmse = np.sqrt(np.mean((y_valid - y_pred)**2))
        mae = metrics.mean_absolute_error(y_valid, y_pred)
        r2 = metrics.r2_score(y_valid, y_pred)
        ratio_results.append([rmse, mae, r2])

    # Find best K for this specific ratio based on MAE (index 1)
    min_index = np.argmin(ratio_results, axis=0)[1]
    best_metrics = ratio_results[min_index] # [RMSE, MAE, R2]

    return {
        'ratio': ratio,
        'mae': best_metrics[1],
        'rmse': best_metrics[0],
        'r2': best_metrics[2],
        'best_k': k_list[min_index]
    }


def run_simulation(num_replications, X_scale, y, ratio_list, k_list,cycle_no):
    all_records = []

    print(f"Starting simulation with {num_replications} replications...")
    start_time = time.time()

    for i in range(num_replications):
        if i % 10 == 0:
            print(f"Running replication {i}/{num_replications}...")

        # 1. RANDOM SPLIT (Crucial for generalization)
        # We vary random_state by 'i' to ensure different splits every time
        if sum(X_scale.columns.isin(['X', 'Y']))==2:
            X_scale["avg"]=0
        X_train_valid, X_test, y_train_valid, y_test = train_test_split(
            X_scale, y, test_size=0.2, random_state=i+cycle_no*100
        )

        # Reset indices
        for obj in [X_train_valid, y_train_valid]:
            obj.reset_index(inplace=True, drop=True)

        X_train, X_valid, y_train, y_valid = train_test_split(
            X_train_valid, y_train_valid, test_size=0.2, random_state=i+cycle_no*100
        )

        for obj in [X_train, X_valid, y_train, y_valid]:
            obj.reset_index(inplace=True, drop=True)

        # 2. PREP DATA
        X_train_space, X_valid_space, X_train_Xs, X_valid_Xs = input_process(X_train, X_valid)

        # 3. PARALLEL EXECUTION FOR RATIOS
        # We run the ratio search in parallel for THIS replication
        results = Parallel(n_jobs=-1, backend='loky')(
            delayed(process_single_ratio)(
                ratio, X_train_space, X_valid_space, X_train_Xs, X_valid_Xs, y_train, X_valid, y_valid, k_list
            ) for ratio in ratio_list
        )

        # 4. STORE DATA
        for res in results:
            all_records.append({
                'Replication_ID': i,
                'Ratio': res['ratio'],
                'Best_K': res['best_k'],
                'MAE': res['mae'],
                'RMSE': res['rmse'],
                'R2': res['r2']
            })

    total_time = time.time() - start_time
    print(f"Simulation complete in {total_time/60:.2f} minutes.")

    return pd.DataFrame(all_records)

def draw_boxplot(df_results, n_reps):
    # Create the boxplot
    plt.figure(figsize=(12, 8))
    sns.boxplot(x='Ratio', y='MAE', data=df_results, palette="Set3")

    plt.title(f'Distribution of Best MAE per Ratio ({n_reps} Replications)')
    plt.xlabel('Spatial Ratio (Lambda)')
    plt.ylabel('Mean Absolute Error (MAE)')
    plt.grid(True, alpha=0.3)
    plt.show()
