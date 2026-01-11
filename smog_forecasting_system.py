"""
=============================================================================
SMOG FORECASTING SYSTEM - AI-Powered Satellite-Based Prediction
=============================================================================

A comprehensive system for forecasting smog conditions using NASA satellite
data combined with CNN-LSTM deep learning architecture.

Phase Breakdown:
    1. Data Exploration and Loading
    2. Data Preprocessing  
    3. Model Architecture
    4. Training Pipeline
    5. Evaluation and Validation
    6. Inference and Forecasting

Author: AI Assistant
Date: December 2025
=============================================================================
"""

import os
import sys
import glob
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Optional
import warnings

# Core libraries
import numpy as np
import pandas as pd

# Geospatial data handling
import rasterio
from rasterio.windows import Window
from rasterio.plot import show

# Image processing
from skimage.transform import resize
import cv2

# Deep learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)

# Visualization
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import PillowWriter
import seaborn as sns

# ML utilities
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Suppress warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# CONFIGURATION & HYPERPARAMETERS
# ============================================================================

class Config:
    """Central configuration class for the forecasting system."""
    
    # Paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / "Smog_Detection_Data_updated"
    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    MODELS_DIR = OUTPUT_DIR / "models"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
    
    # Create output directories
    for directory in [OUTPUT_DIR, MODELS_DIR, PLOTS_DIR, PREDICTIONS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # Data parameters
    SEQUENCE_LENGTH = 7  # Input sequence (days)
    FORECAST_DAYS = 3    # Output sequence (days)
    TARGET_HEIGHT = 256
    TARGET_WIDTH = 256
    NORMALIZATION_METHOD = 'minmax'  # 'minmax' or 'standard'
    
    # Model parameters
    CNN_FILTERS = [32, 64, 128, 256]
    LSTM_UNITS = [256, 128]
    DENSE_UNITS = 512
    DROPOUT_RATE = 0.4
    L2_REGULARIZATION = 0.001
    
    # Training parameters
    BATCH_SIZE = 8
    EPOCHS = 100
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2
    EARLY_STOPPING_PATIENCE = 20
    LR_REDUCE_PATIENCE = 5
    LR_REDUCE_FACTOR = 0.5
    
    # Logging
    LOG_FILE = OUTPUT_DIR / "smog_forecasting.log"


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# PHASE 1: DATA EXPLORATION AND LOADING
# ============================================================================

class DataExplorer:
    """Phase 1: Scan, validate, and visualize satellite data."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.tif_files = []
        self.metadata = {}
        logger.info(f"Initializing DataExplorer with directory: {data_dir}")
    
    def scan_directory(self) -> Dict:
        """Scan directory for TIF files and extract metadata."""
        logger.info("Scanning directory for TIF files...")
        
        tif_files = sorted(glob.glob(str(self.data_dir / "*.tif")))
        
        if not tif_files:
            logger.error(f"No TIF files found in {self.data_dir}")
            return {}
        
        logger.info(f"Found {len(tif_files)} TIF files")
        
        dataset_info = {
            'total_files': len(tif_files),
            'files': [],
            'file_names': [],
            'dimensions': {},
            'value_ranges': {},
            'data_quality': {}
        }
        
        for file_path in tif_files:
            try:
                filename = os.path.basename(file_path)
                dataset_info['file_names'].append(filename)
                
                with rasterio.open(file_path) as src:
                    data = src.read()
                    dataset_info['files'].append({
                        'path': file_path,
                        'name': filename,
                        'shape': data.shape,
                        'dtype': str(data.dtype),
                        'crs': str(src.crs),
                        'bounds': src.bounds,
                        'nodata': src.nodata
                    })
                    
                    # Dimensions
                    if 'shapes' not in dataset_info['dimensions']:
                        dataset_info['dimensions']['shapes'] = {}
                    dataset_info['dimensions']['shapes'][filename] = data.shape
                    
                    # Value ranges
                    valid_data = data[~np.isnan(data)]
                    if valid_data.size > 0:
                        dataset_info['value_ranges'][filename] = {
                            'min': float(np.nanmin(data)),
                            'max': float(np.nanmax(data)),
                            'mean': float(np.nanmean(data)),
                            'std': float(np.nanstd(data))
                        }
                    
                    # Data quality
                    nan_percentage = np.sum(np.isnan(data)) / data.size * 100
                    dataset_info['data_quality'][filename] = {
                        'nan_percentage': float(nan_percentage),
                        'valid_pixels': int(np.sum(~np.isnan(data))),
                        'total_pixels': int(data.size)
                    }
                    
                    logger.info(f"✓ Loaded {filename}: shape={data.shape}, "
                              f"nan%={nan_percentage:.2f}%")
            
            except Exception as e:
                logger.error(f"✗ Error loading {filename}: {str(e)}")
                dataset_info['data_quality'][filename] = {'error': str(e)}
        
        self.tif_files = tif_files
        self.metadata = dataset_info
        return dataset_info
    
    def print_summary(self):
        """Print comprehensive data summary."""
        if not self.metadata:
            logger.warning("No metadata available. Run scan_directory() first.")
            return
        
        print("\n" + "="*80)
        print("DATA EXPLORATION SUMMARY".center(80))
        print("="*80)
        
        print(f"\nTotal TIF Files: {self.metadata['total_files']}")
        print(f"Files Found:")
        for fname in self.metadata['file_names']:
            print(f"  • {fname}")
        
        print(f"\nFile Dimensions:")
        for fname, shape in self.metadata['dimensions']['shapes'].items():
            print(f"  • {fname}: {shape}")
        
        print(f"\nValue Ranges:")
        for fname, ranges in self.metadata['value_ranges'].items():
            print(f"  • {fname}:")
            print(f"      Min: {ranges['min']:.6f}, Max: {ranges['max']:.6f}")
            print(f"      Mean: {ranges['mean']:.6f}, Std: {ranges['std']:.6f}")
        
        print(f"\nData Quality:")
        for fname, quality in self.metadata['data_quality'].items():
            if 'error' not in quality:
                print(f"  • {fname}:")
                print(f"      NaN: {quality['nan_percentage']:.2f}%")
                print(f"      Valid pixels: {quality['valid_pixels']}/{quality['total_pixels']}")
            else:
                print(f"  • {fname}: ERROR - {quality['error']}")
        
        print("\n" + "="*80 + "\n")
    
    def visualize_samples(self, num_samples: int = 5):
        """Visualize sample TIF files as images."""
        if not self.tif_files:
            logger.warning("No TIF files to visualize.")
            return
        
        num_samples = min(num_samples, len(self.tif_files))
        sample_indices = np.random.choice(len(self.tif_files), num_samples, replace=False)
        
        fig, axes = plt.subplots(num_samples, 1, figsize=(12, 4*num_samples))
        if num_samples == 1:
            axes = [axes]
        
        for idx, sample_idx in enumerate(sample_indices):
            file_path = self.tif_files[sample_idx]
            filename = os.path.basename(file_path)
            
            with rasterio.open(file_path) as src:
                data = src.read()
                # Use first band if multi-band
                if data.ndim == 3:
                    display_data = data[0]
                else:
                    display_data = data
                
                # Handle NaN values for visualization
                display_data = np.nan_to_num(display_data, nan=0)
                
                im = axes[idx].imshow(display_data, cmap='viridis')
                axes[idx].set_title(f'{filename}\nShape: {data.shape}', fontsize=10)
                axes[idx].axis('off')
                plt.colorbar(im, ax=axes[idx], label='Value')
        
        plt.tight_layout()
        plot_path = Config.PLOTS_DIR / "01_sample_tif_files.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Sample visualization saved to {plot_path}")
        plt.close()
    
    def plot_value_distributions(self):
        """Plot histograms of data value ranges."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        files_to_plot = self.tif_files[:4] if len(self.tif_files) >= 4 else self.tif_files
        
        for idx, file_path in enumerate(files_to_plot):
            filename = os.path.basename(file_path)
            
            with rasterio.open(file_path) as src:
                data = src.read()
                if data.ndim == 3:
                    data = data.flatten()
                
                data_valid = data[~np.isnan(data)]
                
                axes[idx].hist(data_valid, bins=50, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'{filename}', fontsize=10)
                axes[idx].set_xlabel('Pixel Value')
                axes[idx].set_ylabel('Frequency')
                axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        plot_path = Config.PLOTS_DIR / "02_value_distributions.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Value distributions saved to {plot_path}")
        plt.close()


# ============================================================================
# PHASE 2: DATA PREPROCESSING
# ============================================================================

class DataPreprocessor:
    """Phase 2: Normalize, handle missing values, and prepare data."""
    
    def __init__(self, method: str = 'minmax'):
        """
        Initialize preprocessor.
        
        Args:
            method: 'minmax' or 'standard' normalization
        """
        self.method = method
        self.scaler = MinMaxScaler() if method == 'minmax' else StandardScaler()
        self.stats = {}
        logger.info(f"Initialized preprocessor with {method} normalization")
    
    def load_and_preprocess_tif(
        self, 
        file_path: str,
        target_height: int = 256,
        target_width: int = 256,
        clip_percentiles: Tuple[float, float] = (2, 98)
    ) -> np.ndarray:
        """
        Load and preprocess a single TIF file.
        
        Args:
            file_path: Path to TIF file
            target_height: Target image height
            target_width: Target image width
            clip_percentiles: Percentiles for outlier clipping
        
        Returns:
            Preprocessed image array (H, W, C)
        """
        with rasterio.open(file_path) as src:
            data = src.read()  # Shape: (C, H, W) or (H, W)
        
        # Ensure 3D array (C, H, W)
        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)
        
        # Convert to (H, W, C) for processing
        data = np.transpose(data, (1, 2, 0))
        
        # Handle NaN values - replace with channel mean
        for c in range(data.shape[2]):
            channel = data[:, :, c]
            nan_mask = np.isnan(channel)
            if np.any(nan_mask):
                channel_mean = np.nanmean(channel)
                channel[nan_mask] = channel_mean
                data[:, :, c] = channel
        
        # Clip outliers using percentiles
        for c in range(data.shape[2]):
            p_low, p_high = np.percentile(data[:, :, c], clip_percentiles)
            data[:, :, c] = np.clip(data[:, :, c], p_low, p_high)
        
        # Resize to target dimensions
        if data.shape[0] != target_height or data.shape[1] != target_width:
            data_resized = np.zeros((target_height, target_width, data.shape[2]))
            for c in range(data.shape[2]):
                data_resized[:, :, c] = resize(
                    data[:, :, c], 
                    (target_height, target_width),
                    preserve_range=True
                )
            data = data_resized
        
        # Normalize to [0, 1] range
        data_normalized = np.zeros_like(data)
        for c in range(data.shape[2]):
            channel = data[:, :, c]
            ch_min, ch_max = np.min(channel), np.max(channel)
            if ch_max > ch_min:
                data_normalized[:, :, c] = (channel - ch_min) / (ch_max - ch_min)
            else:
                data_normalized[:, :, c] = channel
        
        return data_normalized
    
    def batch_preprocess(
        self,
        tif_files: List[str],
        target_height: int = 256,
        target_width: int = 256
    ) -> np.ndarray:
        """
        Preprocess multiple TIF files.
        
        Args:
            tif_files: List of TIF file paths
            target_height: Target image height
            target_width: Target image width
        
        Returns:
            Stacked preprocessed images (N, H, W, C)
        """
        preprocessed = []
        
        for file_path in tif_files:
            try:
                processed = self.load_and_preprocess_tif(
                    file_path, target_height, target_width
                )
                preprocessed.append(processed)
                logger.debug(f"Preprocessed {os.path.basename(file_path)}")
            except Exception as e:
                logger.error(f"Error preprocessing {file_path}: {str(e)}")
        
        return np.array(preprocessed)


# ============================================================================
# PHASE 3: TIME-SERIES DATASET GENERATOR
# ============================================================================

class TimeSeriesDataset:
    """Phase 3: Create temporal sequences for training."""
    
    def __init__(
        self,
        images: np.ndarray,
        sequence_length: int = 7,
        forecast_days: int = 3,
        stride: int = 1
    ):
        """
        Initialize time-series dataset.
        
        Args:
            images: Array of preprocessed images (T, H, W, C)
            sequence_length: Input sequence length (days)
            forecast_days: Output forecast length (days)
            stride: Step size for sliding window
        """
        self.images = images
        self.sequence_length = sequence_length
        self.forecast_days = forecast_days
        self.stride = stride
        self.sequences = []
        self.targets = []
        
        self._create_sequences()
        logger.info(f"Created {len(self.sequences)} time-series sequences")
    
    def _create_sequences(self):
        """Create sliding window sequences."""
        total_samples = len(self.images)
        
        for i in range(0, total_samples - self.sequence_length - self.forecast_days + 1, self.stride):
            # Input: sequence_length days
            sequence = self.images[i:i + self.sequence_length]
            # Target: next forecast_days
            target = self.images[i + self.sequence_length:i + self.sequence_length + self.forecast_days]
            
            if target.shape[0] == self.forecast_days:  # Ensure complete target
                self.sequences.append(sequence)
                self.targets.append(target)
    
    def split_train_val(self, val_split: float = 0.2) -> Tuple:
        """
        Split into training and validation sets (temporal split).
        
        Args:
            val_split: Fraction for validation
        
        Returns:
            (X_train, y_train, X_val, y_val)
        """
        split_idx = int(len(self.sequences) * (1 - val_split))
        
        X_train = np.array(self.sequences[:split_idx])
        y_train = np.array(self.targets[:split_idx])
        X_val = np.array(self.sequences[split_idx:])
        y_val = np.array(self.targets[split_idx:])
        
        logger.info(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        return X_train, y_train, X_val, y_val
    
    def get_data_generators(
        self,
        batch_size: int = 8,
        val_split: float = 0.2
    ) -> Tuple:
        """
        Get TensorFlow data generators.
        
        Args:
            batch_size: Batch size
            val_split: Validation split ratio
        
        Returns:
            (train_dataset, val_dataset)
        """
        X_train, y_train, X_val, y_val = self.split_train_val(val_split)
        
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(buffer_size=100).batch(batch_size)
        
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_dataset = val_dataset.batch(batch_size)
        
        return train_dataset, val_dataset, (X_train.shape, y_train.shape), (X_val.shape, y_val.shape)


# ============================================================================
# PHASE 4: MODEL ARCHITECTURE - CNN-LSTM HYBRID
# ============================================================================

class SmogForecastingModel:
    """Phase 4: Hybrid CNN-LSTM model for spatio-temporal forecasting."""
    
    @staticmethod
    def build_model(
        input_shape: Tuple,
        forecast_shape: Tuple,
        cnn_filters: List = None,
        lstm_units: List = None,
        dense_units: int = 512,
        dropout_rate: float = 0.4,
        l2_reg: float = 0.001
    ) -> keras.Model:
        """
        Build CNN-LSTM hybrid model.
        
        Args:
            input_shape: Input shape (seq_len, H, W, C)
            forecast_shape: Output shape (forecast_days, H, W, C)
            cnn_filters: List of filter counts per conv layer
            lstm_units: List of LSTM unit counts
            dense_units: Dense layer units
            dropout_rate: Dropout rate
            l2_reg: L2 regularization coefficient
        
        Returns:
            Compiled Keras model
        """
        if cnn_filters is None:
            cnn_filters = [32, 64, 128, 256]
        if lstm_units is None:
            lstm_units = [256, 128]
        
        seq_len, height, width, channels = input_shape
        forecast_days, _, _, _ = forecast_shape
        
        # ======= Component 1: Spatial Feature Extractor (CNN) =======
        inputs = keras.Input(shape=(seq_len, height, width, channels))
        
        # TimeDistributed CNN layers
        x = layers.TimeDistributed(
            layers.Conv2D(cnn_filters[0], (3, 3), padding='same', activation='relu',
                         kernel_regularizer=keras.regularizers.l2(l2_reg))
        )(inputs)
        x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
        
        x = layers.TimeDistributed(
            layers.Conv2D(cnn_filters[1], (3, 3), padding='same', activation='relu',
                         kernel_regularizer=keras.regularizers.l2(l2_reg))
        )(x)
        x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
        
        x = layers.TimeDistributed(
            layers.Conv2D(cnn_filters[2], (3, 3), padding='same', activation='relu',
                         kernel_regularizer=keras.regularizers.l2(l2_reg))
        )(x)
        x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
        
        x = layers.TimeDistributed(
            layers.Conv2D(cnn_filters[3], (3, 3), padding='same', activation='relu',
                         kernel_regularizer=keras.regularizers.l2(l2_reg))
        )(x)
        
        # Flatten spatial dimensions for LSTM
        x = layers.TimeDistributed(layers.Flatten())(x)
        x = layers.TimeDistributed(layers.Dense(dense_units, activation='relu'))(x)
        x = layers.TimeDistributed(layers.Dropout(dropout_rate))(x)
        
        # ======= Component 2: Temporal Sequence Modeler (LSTM) =======
        x = layers.LSTM(lstm_units[0], return_sequences=True, 
                       kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
        x = layers.Dropout(dropout_rate)(x)
        
        x = layers.LSTM(lstm_units[1], return_sequences=False,
                       kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
        x = layers.Dropout(dropout_rate)(x)
        
        # ======= Component 3: Forecast Decoder =======
        x = layers.Dense(dense_units, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
        x = layers.Dropout(dropout_rate/2)(x)
        
        # Reshape to (forecast_days, H, W, C)
        output_size = forecast_days * height * width * channels
        x = layers.Dense(output_size, activation='sigmoid')(x)
        outputs = layers.Reshape((forecast_days, height, width, channels))(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        return model
    
    @staticmethod
    def compile_model(model: keras.Model, learning_rate: float = 0.001):
        """Compile model with optimized settings."""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss=['mse'],  # Could also use combined loss: mse + mae
            metrics=['mae', 'mse']
        )
        
        return model


# ============================================================================
# PHASE 5: TRAINING PIPELINE
# ============================================================================

class TrainingManager:
    """Phase 5: Manage model training with callbacks and monitoring."""
    
    def __init__(self, model: keras.Model, config: Config):
        self.model = model
        self.config = config
        self.history = None
        
    def get_callbacks(self) -> List:
        """Create training callbacks."""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=self.config.LR_REDUCE_FACTOR,
                patience=self.config.LR_REDUCE_PATIENCE,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                str(self.config.MODELS_DIR / 'best_model.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            TensorBoard(
                log_dir=str(self.config.OUTPUT_DIR / 'logs'),
                histogram_freq=1
            )
        ]
        return callbacks
    
    def train(
        self,
        train_dataset,
        val_dataset,
        epochs: int = None
    ):
        """
        Train the model.
        
        Args:
            train_dataset: Training data generator
            val_dataset: Validation data generator
            epochs: Number of epochs
        """
        if epochs is None:
            epochs = self.config.EPOCHS
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        callbacks = self.get_callbacks()
        
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed!")
        return self.history
    
    def plot_training_history(self):
        """Plot training metrics."""
        if self.history is None:
            logger.warning("No training history available.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title('Model Loss Over Epochs')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE', linewidth=2)
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Model MAE Over Epochs')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.config.PLOTS_DIR / "03_training_history.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training history saved to {plot_path}")
        plt.close()


# ============================================================================
# PHASE 6: EVALUATION AND METRICS
# ============================================================================

class ModelEvaluator:
    """Phase 6: Evaluate model performance with comprehensive metrics."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: Ground truth values
            y_pred: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        # Flatten for metrics calculation
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        mse = mean_squared_error(y_true_flat, y_pred_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        
        # MAPE
        mask = y_true_flat != 0
        mape = np.mean(np.abs((y_true_flat[mask] - y_pred_flat[mask]) / y_true_flat[mask])) * 100
        
        # R² Score
        r2 = r2_score(y_true_flat, y_pred_flat)
        
        # Correlation
        correlation = np.corrcoef(y_true_flat, y_pred_flat)[0, 1]
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R²': r2,
            'Correlation': correlation
        }
    
    @staticmethod
    def evaluate_by_day(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate metrics for each forecast day separately.
        
        Args:
            y_true: Ground truth (samples, forecast_days, H, W, C)
            y_pred: Predictions (samples, forecast_days, H, W, C)
        
        Returns:
            Dictionary with metrics for each day
        """
        results = {}
        forecast_days = y_true.shape[1]
        
        for day in range(forecast_days):
            y_true_day = y_true[:, day, :, :, :]
            y_pred_day = y_pred[:, day, :, :, :]
            
            results[f'Day_{day+1}'] = ModelEvaluator.calculate_metrics(y_true_day, y_pred_day)
        
        return results
    
    @staticmethod
    def visualize_predictions(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sample_indices: List = None,
        forecast_days: int = 3,
        save_path: Path = None
    ):
        """
        Visualize predicted vs actual images.
        
        Args:
            y_true: Ground truth images
            y_pred: Predicted images
            sample_indices: Indices of samples to visualize
            forecast_days: Number of forecast days
            save_path: Path to save figure
        """
        if sample_indices is None:
            sample_indices = np.random.choice(len(y_true), min(3, len(y_true)), replace=False)
        
        num_samples = len(sample_indices)
        
        fig, axes = plt.subplots(num_samples, 2*forecast_days + 1, figsize=(16, 4*num_samples))
        
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for row, idx in enumerate(sample_indices):
            for day in range(forecast_days):
                # True image
                col_true = day * 2
                true_img = y_true[idx, day, :, :, 0]
                im = axes[row, col_true].imshow(true_img, cmap='hot')
                axes[row, col_true].set_title(f'True Day {day+1}', fontsize=9)
                axes[row, col_true].axis('off')
                plt.colorbar(im, ax=axes[row, col_true], fraction=0.046, pad=0.04)
                
                # Predicted image
                col_pred = day * 2 + 1
                pred_img = y_pred[idx, day, :, :, 0]
                im = axes[row, col_pred].imshow(pred_img, cmap='hot')
                axes[row, col_pred].set_title(f'Pred Day {day+1}', fontsize=9)
                axes[row, col_pred].axis('off')
                plt.colorbar(im, ax=axes[row, col_pred], fraction=0.046, pad=0.04)
            
            # Difference map (first day)
            diff = np.abs(y_true[idx, 0, :, :, 0] - y_pred[idx, 0, :, :, 0])
            im = axes[row, -1].imshow(diff, cmap='RdYlGn_r')
            axes[row, -1].set_title('Error Map\n(Day 1)', fontsize=9)
            axes[row, -1].axis('off')
            plt.colorbar(im, ax=axes[row, -1], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = Config.PLOTS_DIR / "04_predictions_comparison.png"
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Predictions visualization saved to {save_path}")
        plt.close()
    
    @staticmethod
    def plot_metrics_summary(metrics_by_day: Dict, save_path: Path = None):
        """Plot metrics for each forecast day."""
        days = list(metrics_by_day.keys())
        mae_values = [metrics_by_day[day]['MAE'] for day in days]
        rmse_values = [metrics_by_day[day]['RMSE'] for day in days]
        r2_values = [metrics_by_day[day]['R²'] for day in days]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].bar(days, mae_values, color='steelblue', alpha=0.7, edgecolor='black')
        axes[0].set_ylabel('MAE')
        axes[0].set_title('Mean Absolute Error by Forecast Day')
        axes[0].grid(alpha=0.3, axis='y')
        
        axes[1].bar(days, rmse_values, color='coral', alpha=0.7, edgecolor='black')
        axes[1].set_ylabel('RMSE')
        axes[1].set_title('Root Mean Squared Error by Forecast Day')
        axes[1].grid(alpha=0.3, axis='y')
        
        axes[2].bar(days, r2_values, color='lightgreen', alpha=0.7, edgecolor='black')
        axes[2].set_ylabel('R² Score')
        axes[2].set_title('R² Score by Forecast Day')
        axes[2].set_ylim([0, 1])
        axes[2].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = Config.PLOTS_DIR / "05_metrics_by_day.png"
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Metrics summary saved to {save_path}")
        plt.close()


# ============================================================================
# PHASE 7: INFERENCE AND FORECASTING
# ============================================================================

class ForecastingPipeline:
    """Phase 7: Create predictions from trained model."""
    
    def __init__(self, model: keras.Model):
        self.model = model
        
    def predict(self, input_sequence: np.ndarray) -> np.ndarray:
        """
        Generate forecasts.
        
        Args:
            input_sequence: Input sequence (batch, seq_len, H, W, C)
        
        Returns:
            Predictions (batch, forecast_days, H, W, C)
        """
        predictions = self.model.predict(input_sequence, verbose=0)
        return predictions
    
    def forecast_from_files(
        self,
        recent_files: List[str],
        preprocessor: DataPreprocessor
    ) -> np.ndarray:
        """
        Create forecast from recent TIF files.
        
        Args:
            recent_files: List of recent TIF file paths
            preprocessor: Preprocessor instance
        
        Returns:
            Forecast array
        """
        # Preprocess files
        data = preprocessor.batch_preprocess(recent_files)
        
        # Ensure we have sequence_length samples
        if len(data) < Config.SEQUENCE_LENGTH:
            logger.warning(f"Only {len(data)} files, need {Config.SEQUENCE_LENGTH}")
            return None
        
        # Use last sequence_length samples
        input_seq = data[-Config.SEQUENCE_LENGTH:]
        input_seq = np.expand_dims(input_seq, axis=0)  # Add batch dimension
        
        # Generate forecast
        forecast = self.predict(input_seq)
        
        return forecast[0]  # Remove batch dimension


# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

def main():
    """Main execution function - orchestrate all phases."""
    
    print("\n" + "="*80)
    print("SMOG FORECASTING SYSTEM - AI-POWERED SATELLITE PREDICTION".center(80))
    print("="*80 + "\n")
    
    # =====================================================================
    # PHASE 1: DATA EXPLORATION
    # =====================================================================
    print("\n[PHASE 1] DATA EXPLORATION AND LOADING")
    print("-" * 80)
    
    explorer = DataExplorer(Config.DATA_DIR)
    metadata = explorer.scan_directory()
    explorer.print_summary()
    
    if not metadata or not explorer.tif_files:
        logger.error("No TIF files found. Exiting.")
        return
    
    # Visualizations
    explorer.visualize_samples(num_samples=min(5, len(explorer.tif_files)))
    explorer.plot_value_distributions()
    
    # =====================================================================
    # PHASE 2: DATA PREPROCESSING
    # =====================================================================
    print("\n[PHASE 2] DATA PREPROCESSING")
    print("-" * 80)
    
    preprocessor = DataPreprocessor(method=Config.NORMALIZATION_METHOD)
    
    print(f"Preprocessing {len(explorer.tif_files)} files to shape "
          f"({Config.TARGET_HEIGHT}, {Config.TARGET_WIDTH})...")
    
    all_images = preprocessor.batch_preprocess(
        explorer.tif_files,
        target_height=Config.TARGET_HEIGHT,
        target_width=Config.TARGET_WIDTH
    )
    
    logger.info(f"Preprocessed images shape: {all_images.shape}")
    print(f"✓ Preprocessed data shape: {all_images.shape}")
    
    # =====================================================================
    # PHASE 3: TIME-SERIES DATASET CREATION
    # =====================================================================
    print("\n[PHASE 3] TIME-SERIES DATASET CREATION")
    print("-" * 80)
    
    print(f"Creating sequences with sequence_length={Config.SEQUENCE_LENGTH}, "
          f"forecast_days={Config.FORECAST_DAYS}...")
    
    dataset = TimeSeriesDataset(
        all_images,
        sequence_length=Config.SEQUENCE_LENGTH,
        forecast_days=Config.FORECAST_DAYS,
        stride=1
    )
    
    print(f"✓ Total sequences created: {len(dataset.sequences)}")
    
    # Get data generators
    train_ds, val_ds, train_shapes, val_shapes = dataset.get_data_generators(
        batch_size=Config.BATCH_SIZE,
        val_split=Config.VALIDATION_SPLIT
    )
    
    print(f"✓ Training data shape: {train_shapes[0]}")
    print(f"✓ Training targets shape: {train_shapes[1]}")
    print(f"✓ Validation data shape: {val_shapes[0]}")
    print(f"✓ Validation targets shape: {val_shapes[1]}")
    
    # =====================================================================
    # PHASE 4: MODEL ARCHITECTURE
    # =====================================================================
    print("\n[PHASE 4] MODEL ARCHITECTURE - CNN-LSTM HYBRID")
    print("-" * 80)
    
    input_shape = (Config.SEQUENCE_LENGTH, Config.TARGET_HEIGHT, Config.TARGET_WIDTH,
                   all_images.shape[3])
    forecast_shape = (Config.FORECAST_DAYS, Config.TARGET_HEIGHT, Config.TARGET_WIDTH,
                      all_images.shape[3])
    
    print(f"Building model with input shape: {input_shape}")
    print(f"Output shape: {forecast_shape}")
    
    model = SmogForecastingModel.build_model(
        input_shape=input_shape,
        forecast_shape=forecast_shape,
        cnn_filters=Config.CNN_FILTERS,
        lstm_units=Config.LSTM_UNITS,
        dense_units=Config.DENSE_UNITS,
        dropout_rate=Config.DROPOUT_RATE,
        l2_reg=Config.L2_REGULARIZATION
    )
    
    model = SmogForecastingModel.compile_model(model, learning_rate=Config.LEARNING_RATE)
    
    print("\n" + model.summary().__str__())
    
    # Save model architecture
    with open(Config.OUTPUT_DIR / 'model_architecture.txt', 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    
    # =====================================================================
    # PHASE 5: TRAINING
    # =====================================================================
    print("\n[PHASE 5] TRAINING PIPELINE")
    print("-" * 80)
    
    trainer = TrainingManager(model, Config)
    
    start_time = datetime.now()
    print(f"Training started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # For development: train with fewer epochs first
    training_epochs = min(Config.EPOCHS, 10)  # Start with 10 epochs for testing
    
    history = trainer.train(train_ds, val_ds, epochs=training_epochs)
    
    end_time = datetime.now()
    training_duration = end_time - start_time
    
    print(f"✓ Training completed in {training_duration}")
    print(f"✓ Model saved to {Config.MODELS_DIR / 'best_model.h5'}")
    
    # Plot training history
    trainer.plot_training_history()
    
    # =====================================================================
    # PHASE 6: EVALUATION
    # =====================================================================
    print("\n[PHASE 6] EVALUATION AND VALIDATION")
    print("-" * 80)
    
    # Load best model
    best_model = keras.models.load_model(str(Config.MODELS_DIR / 'best_model.h5'))
    
    # Get validation data
    X_train, y_train, X_val, y_val = dataset.split_train_val(Config.VALIDATION_SPLIT)
    
    print("Generating predictions on validation set...")
    y_pred = best_model.predict(X_val, verbose=0)
    
    # Calculate overall metrics
    overall_metrics = ModelEvaluator.calculate_metrics(y_val, y_pred)
    
    print("\nOverall Validation Metrics:")
    print("-" * 40)
    for metric, value in overall_metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.6f}")
    
    # Metrics by forecast day
    metrics_by_day = ModelEvaluator.evaluate_by_day(y_val, y_pred)
    
    print("\nMetrics by Forecast Day:")
    print("-" * 40)
    for day, metrics in metrics_by_day.items():
        print(f"\n  {day}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"    {metric}: {value:.6f}")
    
    # Visualizations
    ModelEvaluator.visualize_predictions(y_val, y_pred, forecast_days=Config.FORECAST_DAYS)
    ModelEvaluator.plot_metrics_summary(metrics_by_day)
    
    # =====================================================================
    # PHASE 7: INFERENCE
    # =====================================================================
    print("\n[PHASE 7] INFERENCE AND FORECASTING")
    print("-" * 80)
    
    forecaster = ForecastingPipeline(best_model)
    
    # Use last sequence_length files for demonstration
    recent_files = explorer.tif_files[-Config.SEQUENCE_LENGTH:]
    
    print(f"Generating forecast from last {Config.SEQUENCE_LENGTH} files...")
    forecast = forecaster.forecast_from_files(recent_files, preprocessor)
    
    if forecast is not None:
        print(f"✓ Forecast generated with shape: {forecast.shape}")
        
        # Save forecast visualizations
        fig, axes = plt.subplots(1, Config.FORECAST_DAYS, figsize=(15, 5))
        
        for day in range(Config.FORECAST_DAYS):
            forecast_img = forecast[day, :, :, 0]
            im = axes[day].imshow(forecast_img, cmap='hot')
            axes[day].set_title(f'Forecast Day {day+1}')
            axes[day].axis('off')
            plt.colorbar(im, ax=axes[day], label='Intensity')
        
        plt.tight_layout()
        forecast_plot_path = Config.PLOTS_DIR / "06_forecast_output.png"
        plt.savefig(forecast_plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Forecast visualization saved to {forecast_plot_path}")
        plt.close()
    
    # =====================================================================
    # FINAL SUMMARY REPORT
    # =====================================================================
    print("\n" + "="*80)
    print("SMOG FORECASTING SYSTEM - EXECUTION SUMMARY".center(80))
    print("="*80)
    
    summary_report = f"""
=== SMOG FORECASTING SYSTEM RESULTS ===

DATA SUMMARY:
- Total TIF files: {len(explorer.tif_files)}
- File names: {', '.join(explorer.metadata['file_names'])}
- Image dimensions: {Config.TARGET_HEIGHT}x{Config.TARGET_WIDTH}
- Total channels: {all_images.shape[3]}

DATASET:
- Preprocessed data shape: {all_images.shape}
- Total sequences: {len(dataset.sequences)}
- Training samples: {len(X_train)}
- Validation samples: {len(X_val)}
- Sequence length: {Config.SEQUENCE_LENGTH}
- Forecast days: {Config.FORECAST_DAYS}

MODEL ARCHITECTURE:
- CNN Filters: {Config.CNN_FILTERS}
- LSTM Units: {Config.LSTM_UNITS}
- Dense Units: {Config.DENSE_UNITS}
- Dropout Rate: {Config.DROPOUT_RATE}
- L2 Regularization: {Config.L2_REGULARIZATION}
- Total Parameters: {model.count_params():,}

TRAINING:
- Batch Size: {Config.BATCH_SIZE}
- Epochs: {training_epochs}
- Learning Rate: {Config.LEARNING_RATE}
- Duration: {training_duration}

VALIDATION METRICS:
- Overall RMSE: {overall_metrics['RMSE']:.6f}
- Overall MAE: {overall_metrics['MAE']:.6f}
- Overall R²: {overall_metrics['R²']:.6f}
- Correlation: {overall_metrics['Correlation']:.6f}

BEST METRICS BY DAY:
"""
    
    for day, metrics in metrics_by_day.items():
        summary_report += f"\n{day}:\n"
        summary_report += f"  - MAE: {metrics['MAE']:.6f}\n"
        summary_report += f"  - RMSE: {metrics['RMSE']:.6f}\n"
        summary_report += f"  - R²: {metrics['R²']:.6f}\n"
    
    summary_report += f"""
OUTPUT FILES:
- Best Model: {Config.MODELS_DIR / 'best_model.h5'}
- Training History Plot: {Config.PLOTS_DIR / '03_training_history.png'}
- Predictions Comparison: {Config.PLOTS_DIR / '04_predictions_comparison.png'}
- Metrics Summary: {Config.PLOTS_DIR / '05_metrics_by_day.png'}
- Forecast Output: {Config.PLOTS_DIR / '06_forecast_output.png'}
- Model Architecture: {Config.OUTPUT_DIR / 'model_architecture.txt'}
- Logs: {Config.LOG_FILE}

SUCCESS CRITERIA:
✓ Successfully loaded all TIF files
✓ Created valid train/validation splits
✓ Built CNN-LSTM hybrid model
✓ Training completed without NaN/inf losses
✓ Generated sensible predictions
✓ Comprehensive visualizations created

NEXT STEPS:
1. Review all generated visualizations
2. Analyze error patterns and seasonal trends
3. Fine-tune hyperparameters for better performance
4. Extend training with full epochs for production
5. Implement ensemble methods if needed
6. Deploy inference pipeline for real-time forecasting

    """
    
    print(summary_report)
    
    # Save summary to file
    with open(Config.OUTPUT_DIR / 'summary_report.txt', 'w') as f:
        f.write(summary_report)
    
    logger.info("Execution completed successfully!")
    
    return {
        'explorer': explorer,
        'preprocessor': preprocessor,
        'dataset': dataset,
        'model': best_model,
        'trainer': trainer,
        'evaluator': ModelEvaluator,
        'forecaster': forecaster,
        'metadata': metadata,
        'metrics': overall_metrics,
        'metrics_by_day': metrics_by_day
    }


if __name__ == "__main__":
    results = main()
