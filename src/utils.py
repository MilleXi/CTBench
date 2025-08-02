import numpy as np
import os
import pandas as pd
import json

def save_returns(generated_samples: np.ndarray, train_returns_windowed: np.ndarray, scaler, base_path: str, timestamp: str = None):
    """
    Save generated samples, train returns windowed data, and the scaler state to disk.
    
    Args:
        generated_samples: numpy array of generated samples
        train_returns_windowed: numpy array of windowed train returns
        scaler: StandardScaler object whose state (mean and std) needs to be saved
        base_path: base directory to save the files
        timestamp: optional timestamp string to make filenames unique
    """
    # Create directory if it doesn't exist
    os.makedirs(base_path, exist_ok=True)
    
    # Generate timestamp if not provided
    if timestamp is None:
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    
    # Create filenames
    gen_samples_file = os.path.join(base_path, f'generated_samples_{timestamp}.npz')
    train_returns_file = os.path.join(base_path, f'train_returns_windowed_{timestamp}.npz')
    scaler_file = os.path.join(base_path, f'scaler_{timestamp}.npz') # New file for scaler
    
    # Save arrays with compression
    np.savez_compressed(gen_samples_file, data=generated_samples)
    np.savez_compressed(train_returns_file, data=train_returns_windowed)
    # Save scaler state
    np.savez_compressed(scaler_file, mean=scaler.get_mean(), std=scaler.get_std()) 
    
    print(f"Saved generated samples to: {gen_samples_file}")
    print(f"Saved train returns to: {train_returns_file}")
    print(f"Saved scaler state to: {scaler_file}") # Print statement for scaler file
    
    # Save metadata
    metadata = {
        'generated_samples_shape': generated_samples.shape,
        'train_returns_shape': train_returns_windowed.shape,
        'timestamp': timestamp
    }
    
    metadata_file = os.path.join(base_path, f'returns_metadata_{timestamp}.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return timestamp

def load_returns(base_path: str, timestamp: str) -> tuple:
    """
    Load generated samples, train returns windowed data, and the scaler from disk.
    
    Args:
        base_path: base directory where files are stored
        timestamp: timestamp string used when saving the files
    
    Returns:
        tuple: (generated_samples, train_returns_windowed, scaler)
    """
    gen_samples_file = os.path.join(base_path, f'generated_samples_{timestamp}.npz')
    train_returns_file = os.path.join(base_path, f'train_returns_windowed_{timestamp}.npz')
    scaler_file = os.path.join(base_path, f'scaler_{timestamp}.npz') # Scaler file path
    
    if not os.path.exists(gen_samples_file) or not os.path.exists(train_returns_file):
        raise FileNotFoundError(f"Could not find saved returns or scaler files for timestamp {timestamp}")
    
    # Load arrays
    generated_samples = np.load(gen_samples_file)['data']
    train_returns_windowed = np.load(train_returns_file)['data']
    
    if os.path.exists(scaler_file):
        scaler_data = np.load(scaler_file)
        scaler = StandardScaler()
        scaler.mean_ = scaler_data['mean']
        scaler.std_ = scaler_data['std']
    else:
        scaler = None
    
    print(f"Loaded generated samples shape: {generated_samples.shape}")
    print(f"Loaded train returns shape: {train_returns_windowed.shape}")
    print(f"Loaded scaler state from: {scaler_file}") # Print statement for scaler
    
    return generated_samples, train_returns_windowed, scaler

class MinMaxScaler():
    """Min Max normalizer.
    Args:
    - data: original data

    Returns:
    - norm_data: normalized data
    """
    def fit_transform(self, data): 
        self.fit(data)
        scaled_data = self.transform(data)
        return scaled_data


    def fit(self, data):    
        self.mini = np.min(data, 0)
        self.range = np.max(data, 0) - self.mini
        return self
        

    def transform(self, data):
        numerator = data - self.mini
        scaled_data = numerator / (self.range + 1e-7)
        return scaled_data

    
    def inverse_transform(self, data):
        data *= self.range
        data += self.mini
        return data
    

def make_sure_path_exist(path):
    if os.path.isdir(path) and not path.endswith(os.sep):
        dir_path = path
    else:
        # Extract the directory part of the path
        dir_path = os.path.dirname(path)
    os.makedirs(dir_path, exist_ok=True)


class StandardScaler():
    """
    Standard Scaler normalizes data using the mean and standard deviation.
    Follows scikit-learn's Scaler API.
    """
    def fit(self, data):
        """
        Compute the mean and standard deviation to be used for later scaling.
        Ensures mean_ and std_ are stored as numpy arrays.
        """
        # Calculate mean and std
        mean_val = np.mean(data, axis=0)
        std_val = np.std(data, axis=0)

        # Explicitly convert to numpy array if they are pandas Series
        if isinstance(mean_val, pd.Series):
            self.mean_ = mean_val.values
        else:
            self.mean_ = np.asarray(mean_val) # Ensure it's array otherwise

        if isinstance(std_val, pd.Series):
            self.std_ = std_val.values
        else:
            self.std_ = np.asarray(std_val) # Ensure it's array otherwise

        # Add a small epsilon to std deviation to avoid division by zero
        self.std_[self.std_ == 0] = 1e-7
        return self

    def transform(self, data):
        """
        Perform standardization by centering and scaling.

        Args:
            data: The data to scale according to the fitted mean and std.

        Returns:
            np.ndarray: Scaled data.
        """
        if not hasattr(self, 'mean_') or not hasattr(self, 'std_'):
            # Or raise a more specific error like NotFittedError from sklearn.exceptions
            raise ValueError("This StandardScaler instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
        return (data - self.mean_) / self.std_

    def fit_transform(self, data):
        """
        Fit to data, then transform it.

        Args:
            data: The data to fit and transform.

        Returns:
            np.ndarray: Transformed data.
        """
        self.fit(data)
        return self.transform(data)

    def inverse_transform(self, X):
        # Assuming self.scale_ and self.mean_ were stored during fit
        # and X is a NumPy array with shape (n_samples, n_features)
        if not hasattr(self, 'std_') or not hasattr(self, 'mean_'):
             raise ValueError("Scaler has not been fitted.")
        # Ensure X is numpy array
        X_np = np.asarray(X)
        if X_np.shape[1] != len(self.mean_):
             raise ValueError(f"Input shape mismatch: expected {len(self.mean_)} features, got {X_np.shape[1]}")

        # Perform inverse scaling using numpy broadcasting
        X_unscaled = X_np * self.std_ + self.mean_
        return X_unscaled
    
    def get_mean(self):
        return self.mean_
    
    def get_std(self):
        return self.std_