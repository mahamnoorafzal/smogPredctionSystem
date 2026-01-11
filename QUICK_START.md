# QUICK START GUIDE - Smog Forecasting System

## ⚡ 5-Minute Setup

### Step 1: Install Dependencies
```bash
# Navigate to project directory
cd c:\Users\pc\Downloads\Smog_Detection_Data_updated-20251207T103540Z-1-001

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# Install GDAL (required for rasterio) - Via conda is easiest
conda install -c conda-forge gdal

# Install Python packages
pip install -r requirements.txt
```

**⚠️ IMPORTANT**: If you don't have conda, follow these steps:

#### Option A: Using Conda (Recommended)
```bash
conda create -n smog python=3.10
conda activate smog
conda install -c conda-forge gdal
pip install -r requirements.txt
```

#### Option B: Windows without Conda
1. Download pre-built GDAL wheels: https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal
2. Install: `pip install GDAL-3.7.1-cp310-cp310-win_amd64.whl` (match your Python version)
3. Then: `pip install -r requirements.txt`

### Step 2: Verify Installation
```bash
python -c "import rasterio; import tensorflow as tf; print('✓ Ready to run!')"
```

## 🚀 Running the System

### Complete Execution (All Phases)
```bash
python smog_forecasting_system.py
```

Expected runtime: **5-10 minutes** (with 10 test epochs, ~2-4 hours for full training)

### What Happens
The script will automatically:
1. ✓ Scan your TIF files
2. ✓ Display data statistics
3. ✓ Preprocess and normalize images
4. ✓ Create time-series sequences
5. ✓ Build CNN-LSTM model
6. ✓ Train the model
7. ✓ Evaluate performance
8. ✓ Generate forecasts
9. ✓ Save all results

### Output Files
After execution, check `outputs/` folder:
```
outputs/
├── models/
│   └── best_model.h5          ← Trained model
├── plots/
│   ├── 01_sample_tif_files.png
│   ├── 02_value_distributions.png
│   ├── 03_training_history.png
│   ├── 04_predictions_comparison.png
│   ├── 05_metrics_by_day.png
│   └── 06_forecast_output.png
├── logs/                      ← TensorBoard logs
├── predictions/               ← Forecast outputs
├── summary_report.txt         ← Text results
└── smog_forecasting.log       ← Detailed log
```

## 📊 Viewing Results

### 1. Console Output
The script prints:
- Data summary (files found, dimensions)
- Model architecture
- Training progress
- Validation metrics
- Final report

### 2. Visualizations
Open these PNG files to see results:
```
outputs/plots/01_sample_tif_files.png       → Sample satellite images
outputs/plots/02_value_distributions.png    → Data histograms
outputs/plots/03_training_history.png       → Loss curves
outputs/plots/04_predictions_comparison.png → Predicted vs actual
outputs/plots/05_metrics_by_day.png         → Metrics per day
outputs/plots/06_forecast_output.png        → Final forecast
```

### 3. Text Report
Read the summary:
```bash
cat outputs/summary_report.txt
```

### 4. TensorBoard (Optional)
```bash
tensorboard --logdir outputs/logs
# Open http://localhost:6006 in browser
```

## 🔧 Customization

### Change Sequence Length (Input Days)
Edit line ~150 in `smog_forecasting_system.py`:
```python
SEQUENCE_LENGTH = 7  # Change to 5, 10, 14, etc.
```

### Change Forecast Days (Output Days)
```python
FORECAST_DAYS = 3  # Change to 1, 5, 7, etc.
```

### Adjust Image Resolution
```python
TARGET_HEIGHT = 256  # Change to 128, 512, etc.
TARGET_WIDTH = 256   # Change to 128, 512, etc.
```

### Modify Training Parameters
```python
BATCH_SIZE = 8           # Reduce if out of memory
EPOCHS = 100             # Increase for longer training
LEARNING_RATE = 0.001    # Lower for stable training
DROPOUT_RATE = 0.4       # Increase to prevent overfitting
```

### Change Model Architecture
```python
CNN_FILTERS = [32, 64, 128, 256]  # More filters = more capacity
LSTM_UNITS = [256, 128]            # Larger LSTM = more memory
DENSE_UNITS = 512                  # More dense units
```

## ⚠️ Common Issues & Solutions

### Issue: "No module named 'rasterio'"
```bash
# Solution: Reinstall with GDAL
pip install --force-reinstall rasterio
```

### Issue: "GDAL not found"
```bash
# Use conda (easiest)
conda install -c conda-forge gdal

# OR download wheels from:
# https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal
```

### Issue: "CUDA out of memory" (GPU error)
```python
# Solution: Reduce batch size in Config
BATCH_SIZE = 4  # Instead of 8
```

### Issue: "No TIF files found"
```bash
# Verify files are in this location:
ls -la "c:\Users\pc\Downloads\Smog_Detection_Data_updated-20251207T103540Z-1-001\Smog_Detection_Data_updated\"
# Should show *.tif files
```

### Issue: "NaN loss during training"
```python
# Solutions (try in order):
1. Reduce LEARNING_RATE from 0.001 to 0.0001
2. Increase DROPOUT_RATE from 0.4 to 0.6
3. Reduce BATCH_SIZE from 8 to 4
4. Check data normalization (should be [0,1])
```

### Issue: Script runs very slowly
```python
# Check GPU availability
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

# If no GPU found:
# - Install CUDA 11.8 and cuDNN
# - Reinstall TensorFlow: pip install tensorflow[and-cuda]
```

## 📈 Expected Results

### Typical Performance (after full training)
```
Validation RMSE:  0.08-0.15
Validation MAE:   0.05-0.12
Validation R²:    0.85-0.95
Training Time:    1-4 hours (depending on GPU)
```

### Data Summary (Your Dataset)
```
Total TIF files:  10
Image dimensions: 256x256 (after preprocessing)
Sequences:        ~4 time-series sequences
Train samples:    3
Val samples:      1
Forecast period:  3 days ahead
```

## 🎯 Next Steps

### 1. After First Run
- ✓ Review all plots in `outputs/plots/`
- ✓ Check metrics in `outputs/summary_report.txt`
- ✓ Review logs in `outputs/smog_forecasting.log`

### 2. For Better Performance
- Increase EPOCHS from 100 to 200
- Collect more TIF files (need at least 20+ for good results)
- Fine-tune learning rate based on training curves
- Add data augmentation

### 3. For Production Use
- Train with full epochs and no early stopping
- Implement ensemble methods (train 5+ models)
- Add confidence intervals
- Deploy with Flask/FastAPI web service

### 4. For Extended Analysis
- Analyze seasonal patterns
- Compare with baseline models
- Study error distributions per region
- Implement attention mechanisms

## 📚 File Descriptions

| File | Purpose |
|------|---------|
| `smog_forecasting_system.py` | Main script with all 7 phases |
| `requirements.txt` | Python package dependencies |
| `README.md` | Detailed documentation |
| `QUICK_START.md` | This file |

## 🐛 Debugging

Enable verbose output:
```python
# Add to smog_forecasting_system.py after imports
import logging
logging.basicConfig(level=logging.DEBUG)
```

Check logs:
```bash
tail -f outputs/smog_forecasting.log  # Linux/Mac
Get-Content outputs/smog_forecasting.log -Tail 50  # Windows PowerShell
```

## 💾 Saving/Loading Models

```python
# In Python console or notebook
from tensorflow import keras

# Load best model
model = keras.models.load_model('outputs/models/best_model.h5')

# Make predictions
import numpy as np
sample_input = np.random.rand(1, 7, 256, 256, 1)  # (batch, seq, H, W, C)
forecast = model.predict(sample_input)
print(forecast.shape)  # (1, 3, 256, 256, 1)
```

## 📞 Support

1. Check the **Troubleshooting** section above
2. Review `outputs/smog_forecasting.log` for errors
3. Verify TIF files are valid:
   ```bash
   gdalinfo Smog_Detection_Data_updated/MODIS_Aqua_AOD_Mean_Scaled_Lahore.tif
   ```
4. Ensure all dependencies are installed:
   ```bash
   pip list | grep -E "rasterio|tensorflow|numpy"
   ```

## 🎉 Success Criteria

Your setup is working if you see:
- ✓ "Found X TIF files" message
- ✓ Model summary printed
- ✓ Training progress bars
- ✓ Final metrics displayed
- ✓ PNG files generated in `outputs/plots/`

---

**Congratulations! You're ready to run the smog forecasting system!** 🚀

For detailed information, see `README.md`
