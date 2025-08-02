import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from model.utils import create_sliding_windows, reconstruct_from_windows


class ExampleModel(nn.Module):
    """
    A simple CNN-based VAE model for time series windows.
    This is a complete model implementation, not just an adapter.
    """
    def __init__(
        self, 
        window_size=24,
        num_features=None,
        latent_dim=8,
        epochs=20,
        batch_size=256,
        lr=1e-3,
        device=None,
        scaler=None,
        verbose=True
    ):
        super(ExampleModel, self).__init__()
        self.window_size = window_size
        self.num_features = num_features
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.verbose = verbose
        self.scaler = scaler  # Optional scaler (not used in this simple example)
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # CNN layers will be initialized in fit() after we know num_features
        self.encoder_conv1 = None
        self.encoder_conv2 = None
        self.encoder_pool = None
        
        # Latent space layers
        self.fc_mu = None
        self.fc_logvar = None
        
        # Decoder layers
        self.decoder_fc = None
        self.decoder_conv1 = None
        self.decoder_conv2 = None
        self.decoder_upsample = None
        
        # Training flag
        self.is_trained = False
    
    def _initialize_layers(self):
        """Initialize CNN layers after knowing num_features."""
        # Encoder: CNN layers
        self.encoder_conv1 = nn.Conv1d(self.num_features, 32, kernel_size=3, padding=1)
        self.encoder_conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.encoder_pool = nn.AdaptiveAvgPool1d(8)  # Reduce to fixed size
        
        # Latent space
        self.fc_mu = nn.Linear(64 * 8, self.latent_dim)
        self.fc_logvar = nn.Linear(64 * 8, self.latent_dim)
        
        # Decoder
        self.decoder_fc = nn.Linear(self.latent_dim, 64 * 8)
        self.decoder_conv1 = nn.ConvTranspose1d(64, 32, kernel_size=3, padding=1)
        self.decoder_conv2 = nn.ConvTranspose1d(32, self.num_features, kernel_size=3, padding=1)
        self.decoder_upsample = nn.Upsample(size=self.window_size, mode='linear', align_corners=False)
        
        # Move all layers to device
        self.to(self.device)
    
    def encode(self, x):
        """
        Encode input to latent space.
        Args:
            x: tensor of shape (batch_size, num_features, window_size)
        Returns:
            mu, logvar: latent space parameters
        """
        h = F.relu(self.encoder_conv1(x))
        h = F.relu(self.encoder_conv2(h))
        h = self.encoder_pool(h)  # (batch_size, 64, 8)
        h = h.view(h.size(0), -1)  # Flatten: (batch_size, 64*8)
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick for VAE."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        Decode latent vector to reconstruction.
        Args:
            z: latent vector of shape (batch_size, latent_dim)
        Returns:
            reconstruction of shape (batch_size, num_features, window_size)
        """
        h = self.decoder_fc(z)  # (batch_size, 64*8)
        h = h.view(h.size(0), 64, 8)  # (batch_size, 64, 8)
        h = F.relu(self.decoder_conv1(h))
        h = F.relu(self.decoder_conv2(h))
        h = self.decoder_upsample(h)  # (batch_size, num_features, window_size)
        return h
    
    def forward(self, x):
        """
        Forward pass of the VAE.
        Args:
            x: input tensor
        Returns:
            reconstruction, mu, logvar
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        # Handle different input shapes for compatibility
        if x.dim() == 4:  # (B, 1, W, D) format
            B, C, W, D = x.shape
            if C != 1 or W != self.window_size or D != self.num_features:
                raise ValueError(f"Expected input shape (B, 1, {self.window_size}, {self.num_features}) "
                               f"but got {x.shape}")
            # Convert to (B, D, W)
            x = x.squeeze(1).transpose(1, 2)
        elif x.dim() == 3:  # (B, D, W) format - already correct
            pass
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")
        
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        
        # If original input was 4D, convert back
        if len(x.shape) == 3 and hasattr(self, '_return_4d'):
            recon = recon.transpose(1, 2).unsqueeze(1)
        
        return recon, mu, logvar
    
    def sample(self, num_samples):
        """Generate samples from the latent space."""
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        z = torch.randn(num_samples, self.latent_dim, device=self.device)
        samples = self.decode(z)
        return samples
    
    @property
    def model(self):
        """Return self for compatibility."""
        return self
    
    def fit(self, windows, num_features=None):
        """
        Train the model on windowed data.
        
        Args:
            windows: numpy array of shape (num_windows, window_size, num_features)
            num_features: number of features (for compatibility)
        """
        if num_features is None:
            num_features = windows.shape[2]
            
        if self.num_features is None:
            self.num_features = num_features
        elif self.num_features != num_features:
            print(f"Warning: num_features mismatch. Expected {self.num_features}, got {num_features}")
        
        # Initialize layers now that we know num_features
        self._initialize_layers()
        
        print(f"[ExampleModel] Training on {windows.shape[0]} windows of size "
              f"{self.window_size} with {self.num_features} features")
        
        # Create data loader
        # Convert from (num_windows, window_size, num_features) to (num_windows, num_features, window_size)
        windows_transposed = torch.tensor(windows.transpose(0, 2, 1), dtype=torch.float32)
        dataset = TensorDataset(windows_transposed)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Setup optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        
        # Training loop
        self.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            
            for batch_idx, (batch_data,) in enumerate(dataloader):
                batch_data = batch_data.to(self.device)
                optimizer.zero_grad()
                
                # Forward pass
                recon, mu, logvar = self.forward(batch_data)
                
                # Compute loss (reconstruction + KL divergence)
                recon_loss = F.mse_loss(recon, batch_data, reduction='sum')
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.1 * kl_loss  # Beta = 0.1
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if self.verbose and epoch % 5 == 0:
                avg_loss = total_loss / len(dataloader.dataset)
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.6f}")
        
        self.is_trained = True
        print(f"[ExampleModel] Training completed!")
    
    def predict(self, windows):
        """
        Predict reconstruction for given data windows.
        
        Args:
            windows: numpy array of shape (num_windows, window_size, num_features)
            
        Returns:
            numpy array of shape (num_windows, window_size, num_features)
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
            
        self.eval()
        with torch.no_grad():
            # Convert to tensor and transpose
            windows_tensor = torch.tensor(windows.transpose(0, 2, 1), dtype=torch.float32).to(self.device)
            recon, _, _ = self.forward(windows_tensor)
            # Convert back and transpose
            recon_np = recon.cpu().numpy().transpose(0, 2, 1)
            
        return recon_np
    
    def reconstruct(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Reconstruct the full time series from the DataFrame using sliding windows.
        
        Args:
            data: pandas DataFrame of shape (T, num_features)
            
        Returns:
            pandas DataFrame of reconstructed data with same shape as input
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        data_array = data.values.astype(np.float32)
        T, N = data_array.shape
        
        if N != self.num_features:
            print(f"Warning: Feature dimension mismatch. Expected {self.num_features}, got {N}")
        
        # Create sliding windows
        windows = create_sliding_windows(data_array, self.window_size)
        if windows is None or windows.shape[0] == 0:
            return data.copy()
        
        # Get reconstruction for each window
        window_recons = self.predict(windows)
        
        # Reconstruct full series
        recon_array = reconstruct_from_windows(data_array, self.window_size, window_recons)
        recon_df = pd.DataFrame(recon_array, index=data.index, columns=data.columns)
        
        return recon_df
    
    def compute_windowed_residuals_for_training(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute residuals by comparing the last row in each window reconstruction 
        to the actual data.
        
        Args:
            data: pandas DataFrame of shape (T, num_features)
            
        Returns:
            pandas DataFrame of residuals
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        data_array = data.values.astype(np.float32)
        T, N = data_array.shape
        
        if T < self.window_size:
            raise ValueError(f"Not enough data points ({T}) for window size {self.window_size}")
        
        residuals = []
        self.eval()
        
        with torch.no_grad():
            # Loop over each window ending at time t
            for i in range(self.window_size, T + 1):
                window = data_array[i - self.window_size : i, :]  # shape: (window_size, N)
                
                # Convert to tensor and add batch dimension
                window_tensor = torch.tensor(window.T, dtype=torch.float32).unsqueeze(0).to(self.device)
                
                # Get reconstruction
                recon, _, _ = self.forward(window_tensor)
                
                # Get the last time step reconstruction
                last_recon = recon[0, :, -1].cpu().numpy()  # shape: (N,)
                last_actual = data_array[i - 1]  # shape: (N,)
                
                # Compute residual
                residual = last_actual - last_recon
                residuals.append(residual)
        
        # Create DataFrame for residuals
        residuals_array = np.array(residuals)
        recon_index = data.index[self.window_size - 1:]
        residual_df = pd.DataFrame(residuals_array, index=recon_index, columns=data.columns)
        
        return residual_df
    
    def generate(self, num_samples: int) -> np.ndarray:
        """
        Generate synthetic data windows by sampling from the latent space.
        
        Args:
            num_samples: number of samples to generate
            
        Returns:
            numpy array of shape (num_samples, window_size, num_features)
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        self.eval()
        with torch.no_grad():
            # Generate samples from latent space
            generated = self.sample(num_samples)
            # Convert to numpy and transpose
            generated_np = generated.cpu().numpy().transpose(0, 2, 1)
            
        return generated_np
    
    def reconstruct_single_window(self, window_tensor):
        """
        Reconstruct a single window for windowed strategy.
        
        Args:
            window_tensor: torch tensor of shape (window_size, num_features)
            
        Returns:
            torch tensor of shape (num_features,) representing the last time step reconstruction
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet.")
        
        self.eval()
        with torch.no_grad():
            # Add batch dimension and transpose: (1, num_features, window_size)
            window_input = window_tensor.T.unsqueeze(0).to(self.device)
            
            # Get reconstruction
            recon, _, _ = self.forward(window_input)
            
            # Return the last time step: (num_features,)
            last_recon = recon[0, :, -1]
            
        return last_recon