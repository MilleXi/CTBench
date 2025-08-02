import numpy as np
from sklearn.cluster import KMeans
from typing import List

def create_sliding_windows(data_array, window_size):
    """
    Given a 2D array of shape (T, N), create sliding windows of shape
    (num_windows, window_size, N).
    """
    T, N = data_array.shape
    if T < window_size:
        # Return an empty array with the correct dimensions if not enough data
        # Adjusted to return shape (0, window_size, N) for consistency
        print(f"Warning: Not enough data (T={T}) to create a window of size {window_size}. Returning empty array.")
        return np.empty((0, window_size, N))

    num_windows = T - window_size + 1
    windows = []
    for start_idx in range(num_windows):
        window = data_array[start_idx : start_idx + window_size, :]
        windows.append(window)
    # Handle case where num_windows might be 0 after calculation (shouldn't happen with initial check, but safe)
    if not windows:
         return np.empty((0, window_size, N))
    return np.stack(windows, axis=0)  # shape (num_windows, window_size, N)


def reconstruct_from_windows(orig_array, window_size, window_recons):
    """
    Inverse of create_sliding_windows.
    For each time step t >= window_size-1, use the reconstruction from the window
    that ends at t.
    """
    T, N = orig_array.shape
    num_windows = T - window_size + 1
    if num_windows < 1:
        # If there are no windows, return the original array (or handle appropriately)
        # This might happen if T < window_size
        print(f"Warning: Not enough data (T={T}) or no windows ({num_windows}) to reconstruct from window size {window_size}. Returning original array slice.")
        # Decide what to return: empty, original, or partial? For consistency with create_sliding_windows,
        # maybe return an empty array of expected shape or the original if T < window_size.
        # Let's return the original for now if T < window_size
        if T < window_size:
             return orig_array # Or perhaps np.zeros_like(orig_array)? Needs clarification.
        else: # T >= window_size but somehow num_windows < 1? Should not happen.
             return np.zeros((0, N)) # Return empty array consistent with prediction output


    if window_recons.shape[0] != num_windows:
         raise ValueError(f"Number of reconstructed windows ({window_recons.shape[0]}) does not match expected number ({num_windows})")

    recon = np.zeros((T, N), dtype=np.float32)
    # For the first window_size-1 steps, use original values (or zeros, or first window's start?)
    # Using original values seems reasonable for filling the initial gap.
    recon[:window_size-1] = orig_array[:window_size-1]
    # For each subsequent time step, take the last time step of the corresponding window reconstruction
    for i in range(window_size - 1, T):
        w_index = i - window_size + 1
        # Ensure w_index is valid
        if w_index < len(window_recons):
             recon[i] = window_recons[w_index, -1]
        else:
             # This case should ideally not be reached if num_windows calculation is correct
             print(f"Warning: Window index {w_index} out of bounds for window_recons with length {len(window_recons)}")
             # Handle error case, e.g., by using the last available reconstruction or padding
             if len(window_recons) > 0:
                 recon[i] = window_recons[-1, -1] # Use the last step of the last available window
             else: # If window_recons is empty (e.g., T < window_size)
                 # This part might be redundant due to the initial check num_windows < 1
                 # but serves as a safeguard.
                 # We need a value for recon[i]. Using original or zero padding are options.
                 # Let's use the original value for now.
                 recon[i] = orig_array[i]


    return recon


def split_by_kmeans(windows_data: np.ndarray, k: int) -> List[np.ndarray]:
    """
    Splits windowed time series data into k clusters using K-Means.

    Args:
        windows_data: A NumPy array of shape (num_windows, window_size, N).
        k: The number of clusters.

    Returns:
        A list of NumPy arrays, where each array contains the windows
        belonging to one cluster. Returns an empty list if clustering fails
        or if input data is insufficient.
    """
    if windows_data is None or windows_data.ndim != 3:
        print("Error: Invalid input windows_data for K-Means splitting.")
        return []

    num_windows, window_size, n_features = windows_data.shape

    if num_windows < k:
        print(f"Warning: Number of windows ({num_windows}) is less than k ({k}). Returning data as a single cluster.")
        # Return the original data wrapped in a list if it's non-empty
        return [windows_data] if num_windows > 0 else []

    # Reshape data for K-Means: (num_windows, window_size * n_features)
    reshaped_data = windows_data.reshape(num_windows, -1)

    try:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10) # Use n_init='auto' in newer sklearn
        kmeans.fit(reshaped_data)
        labels = kmeans.labels_
    except Exception as e:
        print(f"Error during K-Means fitting: {e}. Returning empty list.")
        return []


    # Group windows by cluster label
    clustered_windows = [[] for _ in range(k)]
    for i in range(num_windows):
        clustered_windows[labels[i]].append(windows_data[i])

    # Convert lists to NumPy arrays, filtering out empty clusters
    result_clusters = []
    for cluster_list in clustered_windows:
        if cluster_list: # Check if the list is not empty
            result_clusters.append(np.stack(cluster_list, axis=0))
        else:
            print("Warning: K-Means resulted in an empty cluster.")

    print(f"Successfully split data into {len(result_clusters)} non-empty clusters.")
    return result_clusters
