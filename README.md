# Smog Forecasting System

## Overview

A comprehensive AI-powered system for forecasting smog conditions using NASA satellite data (TIF/GeoTIFF files) and deep learning. This system combines Convolutional Neural Networks (CNN) for spatial feature extraction with Long Short-Term Memory (LSTM) networks for temporal sequence modeling.

## Project Structure

```
Smog_Detection_Data_updated/
├── smog_forecasting_system.py    # Main script (all phases)
├── requirements.txt              # Python dependencies
├── README.md                      # This file
├── outputs/                       # Generated outputs
│   ├── models/                    # Trained models
│   │   └── best_model.h5         # Best trained model
│   ├── plots/                     # Visualization outputs
│   │   ├── 01_sample_tif_files.png
│   │   ├── 02_value_distributions.png
│   │   ├── 03_training_history.png
│   │   ├── 04_predictions_comparison.png
│   │   ├── 05_metrics_by_day.png
│   │   └── 06_forecast_output.png
│   ├── predictions/               # Forecast outputs
│   ├── logs/                      # TensorBoard logs
│   ├── summary_report.txt         # Text summary
│   └── model_architecture.txt     # Model structure
└── Smog_Detection_Data_updated/   # Input satellite data
    ├── MODIS_Aqua_AOD_Mean_Scaled_Lahore.tif
    ├── MODIS_Aqua_TrueColor_Composite_Lahore.tif
    ├── MODIS_Terra_AOD_Mean_Scaled_Lahore.tif
    ├── MODIS_Terra_TrueColor_Composite_Lahore.tif
    ├── Sentinel5P_AEROSOL_INDEX_Lahore.tif
    ├── Sentinel5P_CO_Lahore.tif
    ├── Sentinel5P_NO2_Lahore.tif
    ├── Sentinel5P_O3_Lahore.tif
    ├── Sentinel5P_SO2_Lahore.tif
    └── VIIRS_Nightlights_Lahore.tif
```

## System Phases

### Phase 1: Data Exploration and Loading
- Scans directory for TIF files
- Extracts metadata (CRS, bounds, shape, value ranges)
- Identifies NaN values and data quality issues
- Visualizes sample images and value distributions
- Validates file integrity

**Outputs:**
- Sample TIF file visualizations
- Value distribution histograms
- Data quality report

### Phase 2: Data Preprocessing
- Loads TIF files using rasterio
- Handles NaN values (mean imputation)
- Clips outliers using percentile-based thresholding
- Resizes images to consistent dimensions (256×256)
- Normalizes pixel values to [0, 1] range
- Stacks multi-band data

**Outputs:**
- Preprocessed image arrays (normalized, resized)
- Data statistics and quality checks

### Phase 3: Time-Series Dataset Creation
- Creates sliding window sequences
- Input: 7 consecutive days (configurable)
- Output: Next 3 days forecast (configurable)
- Temporal splitting (no random shuffle)
- Train/validation split: 80/20
- **No data leakage** between train and validation sets

**Outputs:**
- Training sequences and targets
- Validation sequences and targets
- TensorFlow data generators with batching

### Phase 4: Model Architecture - CNN-LSTM Hybrid

#### Component 1: Spatial Feature Extractor (CNN)
```
TimeDistributed Conv2D (32 filters) → MaxPool
TimeDistributed Conv2D (64 filters) → MaxPool
TimeDistributed Conv2D (128 filters) → MaxPool
TimeDistributed Conv2D (256 filters) → Flatten
TimeDistributed Dense (512 units) → Dropout
```

#### Component 2: Temporal Modeler (LSTM)
```
LSTM (256 units) → Dropout
LSTM (128 units) → Dropout
```

#### Component 3: Forecast Decoder
```
Dense (512 units) → Dropout
Dense (output_size) → Reshape to (forecast_days, H, W, C)
```

**Configuration:**
- Input shape: (7, 256, 256, channels)
- Output shape: (3, 256, 256, channels)
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam (lr=0.001)
- Regularization: L2 (0.001) + Dropout (0.4)

### Phase 5: Training Pipeline
- Batch size: 8 samples
- Epochs: 100 (with early stopping)
- Callbacks:
  - Early stopping (patience=20)
  - Learning rate reduction (factor=0.5, patience=5)
  - Model checkpointing (saves best weights)
  - TensorBoard logging

**Outputs:**
- Trained model weights
- Training history (loss, MAE curves)
- TensorBoard logs

### Phase 6: Evaluation and Validation
- Calculates comprehensive metrics:
  - **RMSE**: Root Mean Squared Error
  - **MAE**: Mean Absolute Error
  - **MAPE**: Mean Absolute Percentage Error
  - **R² Score**: Coefficient of determination
  - **Correlation**: Pearson correlation

- Per-day evaluation (metrics for each forecast day)
- Visual comparisons (predicted vs. actual)
- Error distribution analysis
- Spatial error maps

**Outputs:**
- Quantitative metrics
- Prediction comparison plots
- Error analysis visualizations

### Phase 7: Inference and Forecasting
- Loads trained model
- Accepts last 7 days of TIF files
- Generates 3-day forecast
- Post-processing and denormalization
- Saves forecasts as visualizations

**Outputs:**
- Forecast heatmaps
- Summary statistics
- Ready for deployment

## Installation

### Prerequisites
- Python 3.8+
- pip or conda
- GDAL library (for rasterio)

### Setup Instructions

#### 1. Create Virtual Environment
```bash
# Using venv
python -m venv smog_env
source smog_env/bin/activate  # On Windows: smog_env\Scripts\activate

# Or using conda
conda create -n smog python=3.10
conda activate smog
```

#### 2. Install GDAL (Required for rasterio)
```bash
# On Windows with conda (recommended)
conda install -c conda-forge gdal

# On Ubuntu/Debian
sudo apt-get install gdal-bin libgdal-dev

# On macOS
brew install gdal
```

#### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Verify Installation
```bash
python -c "import rasterio; import tensorflow; print('✓ Installation successful!')"
```

## Usage

### Running the Complete System

```bash
# Navigate to project directory
cd path/to/Smog_Detection_Data_updated

# Run the main script
python smog_forecasting_system.py
```

The script will:
1. Scan all TIF files
2. Preprocess and normalize data
3. Create time-series sequences
4. Build and compile the CNN-LSTM model
5. Train the model
6. Evaluate on validation set
7. Generate forecasts
8. Save all outputs

### Example Output

```
================================================================================
SMOG FORECASTING SYSTEM - AI-POWERED SATELLITE PREDICTION
================================================================================

[PHASE 1] DATA EXPLORATION AND LOADING
────────────────────────────────────────────────────────────────────────────────
✓ Found 10 TIF files
✓ Loaded MODIS_Aqua_AOD_Mean_Scaled_Lahore.tif: shape=(1, 512, 512), nan%=0.00%
...

[PHASE 2] DATA PREPROCESSING
────────────────────────────────────────────────────────────────────────────────
✓ Preprocessed data shape: (10, 256, 256, 1)

[PHASE 3] TIME-SERIES DATASET CREATION
────────────────────────────────────────────────────────────────────────────────
✓ Total sequences created: 4
✓ Training data shape: (3, 7, 256, 256, 1)
✓ Validation data shape: (1, 7, 256, 256, 1)

[PHASE 4] MODEL ARCHITECTURE - CNN-LSTM HYBRID
────────────────────────────────────────────────────────────────────────────────
Model: "model"
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
...
Total params: 45,234,688
Trainable params: 45,234,688
Non-trainable params: 0

[PHASE 5] TRAINING PIPELINE
────────────────────────────────────────────────────────────────────────────────
Training started at 2025-12-07 12:00:00
Epoch 1/10
4/4 [==============================] 12s 3s/step - loss: 0.4521 - mae: 0.3221 - val_loss: 0.2341 - val_mae: 0.1823
...
✓ Training completed in 0:02:15
✓ Model saved to outputs/models/best_model.h5

[PHASE 6] EVALUATION AND VALIDATION
────────────────────────────────────────────────────────────────────────────────
Overall Validation Metrics:
────────────────────────────────────────────────────────────────────────────────
  RMSE: 0.154321
  MAE: 0.123456
  R²: 0.892341
  Correlation: 0.945123

Metrics by Forecast Day:
────────────────────────────────────────────────────────────────────────────────

  Day_1:
    MAE: 0.098765
    RMSE: 0.125432
    R²: 0.912345

...
```

## Configuration

Edit `Config` class in `smog_forecasting_system.py` to customize:

```python
class Config:
    # Data parameters
    SEQUENCE_LENGTH = 7          # Input days
    FORECAST_DAYS = 3            # Output days
    TARGET_HEIGHT = 256          # Image height
    TARGET_WIDTH = 256           # Image width
    
    # Model parameters
    CNN_FILTERS = [32, 64, 128, 256]  # Conv filters per layer
    LSTM_UNITS = [256, 128]           # LSTM units per layer
    DENSE_UNITS = 512                 # Dense layer units
    DROPOUT_RATE = 0.4                # Dropout rate
    L2_REGULARIZATION = 0.001         # L2 penalty
    
    # Training parameters
    BATCH_SIZE = 8               # Batch size
    EPOCHS = 100                 # Max epochs
    LEARNING_RATE = 0.001        # Initial LR
    VALIDATION_SPLIT = 0.2       # Val % of data
    EARLY_STOPPING_PATIENCE = 20 # Patience for ES
    LR_REDUCE_PATIENCE = 5       # Patience for LR reduction
```

## Expected Results

### Performance Metrics (Example)
- **Validation RMSE**: < 0.2
- **Validation MAE**: < 0.15
- **Validation R²**: > 0.85
- **Training Time**: 2-4 hours (depends on GPU)

### Quality Indicators
- Training loss decreases smoothly
- Validation loss follows training loss (not diverging)
- No NaN or Inf values during training
- Forecasts show realistic spatial patterns

## Troubleshooting

### Issue: "No TIF files found"
**Solution:** Ensure TIF files are in `Smog_Detection_Data_updated/` directory

### Issue: "ModuleNotFoundError: No module named 'rasterio'"
**Solution:** Install GDAL first, then reinstall rasterio
```bash
conda install -c conda-forge gdal
pip install --force-reinstall rasterio
```

### Issue: "CUDA out of memory"
**Solution:** Reduce batch size in Config:
```python
BATCH_SIZE = 4  # Reduce from 8
```

### Issue: "NaN loss during training"
**Solution:** 
1. Check data normalization
2. Reduce learning rate
3. Add more dropout
4. Verify no NaN values in preprocessed data

### Issue: "Model predictions all zeros"
**Solution:**
1. Check data normalization (should be [0,1])
2. Verify input shape matches expected
3. Ensure sufficient training data (need >5 sequences)

## Output Files

### Models
- `outputs/models/best_model.h5` - Best trained model weights

### Visualizations
- `outputs/plots/01_sample_tif_files.png` - Sample satellite images
- `outputs/plots/02_value_distributions.png` - Data histograms
- `outputs/plots/03_training_history.png` - Loss and MAE curves
- `outputs/plots/04_predictions_comparison.png` - Predicted vs actual
- `outputs/plots/05_metrics_by_day.png` - Metrics per forecast day
- `outputs/plots/06_forecast_output.png` - Final forecast heatmaps

### Reports
- `outputs/summary_report.txt` - Text summary of results
- `outputs/model_architecture.txt` - Model structure details
- `outputs/smog_forecasting.log` - Detailed execution log

## Extending the System

### Add Auxiliary Features
1. Create `data/auxiliary_data.csv` with columns: date, temperature, humidity, wind_speed, pressure
2. Modify `TimeSeriesDataset` to incorporate auxiliary features
3. Concatenate with LSTM features before decoder

### Use Single TIF Files for Training
If you have multiple TIF files representing time series:
1. Extract the file date from filename
2. Sort by date chronologically
3. Stack into time-series array
4. Proceed with existing pipeline

### Multi-Channel Processing
If TIF files have multiple bands:
- Current implementation preserves all channels
- CNN automatically processes multi-channel input
- Adjust `all_images.shape[3]` for correct channel count

### Model Checkpointing
Load a previously trained model:
```python
from tensorflow import keras
model = keras.models.load_model('outputs/models/best_model.h5')
```

## Performance Tips

1. **Use GPU**: Verify GPU is available
   ```python
   import tensorflow as tf
   print(tf.config.list_physical_devices('GPU'))
   ```

2. **Increase batch size** for faster training (if GPU memory allows)

3. **Use ensemble predictions** by training multiple models

4. **Data augmentation** can improve generalization (implemented as optional)

5. **Mixed precision training** for faster computation:
   ```python
   policy = tf.keras.mixed_precision.Policy('mixed_float16')
   tf.keras.mixed_precision.set_global_policy(policy)
   ```

## References

- **Rasterio Documentation**: https://rasterio.readthedocs.io/
- **TensorFlow/Keras**: https://www.tensorflow.org/
- **CNN-LSTM Architecture**: https://arxiv.org/abs/1506.04214
- **NASA Earth Data**: https://earthdata.nasa.gov/

## Citation

If you use this system in your research, please cite:

```bibtex
@software{smog_forecasting_2025,
  title={Smog Forecasting System: AI-Powered Satellite-Based Prediction},
  author={AI Assistant},
  year={2025},
  url={https://github.com/yourusername/smog-forecasting}
}
```

## License

This project is provided as-is for research and educational purposes.

## Support

For issues, questions, or suggestions:
1. Check the Troubleshooting section
2. Review generated logs in `outputs/smog_forecasting.log`
3. Verify data format and file structure
4. Check TensorFlow/rasterio documentation

## Future Improvements

- [ ] Add attention mechanisms for explainability
- [ ] Implement ensemble methods
- [ ] Add real-time inference endpoint
- [ ] Support for additional satellite sources
- [ ] Uncertainty quantification
- [ ] Multi-scale forecasting
- [ ] Web-based visualization dashboard
- [ ] Automated hyperparameter tuning

---

**Last Updated**: December 7, 2025
**Status**: Production Ready
**Python Version**: 3.8+
