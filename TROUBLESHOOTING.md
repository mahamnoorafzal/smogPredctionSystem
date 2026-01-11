# Troubleshooting Guide - Smog Forecasting System

## Common Issues and Solutions

### Installation Issues

#### Issue 1: "ModuleNotFoundError: No module named 'rasterio'"

**Symptoms:**
```
ModuleNotFoundError: No module named 'rasterio'
or
ERROR: Could not find a version that satisfies the requirement
```

**Root Cause:** Rasterio requires GDAL which is not installed.

**Solutions (in order):**

1. **Using Conda (Recommended)**
   ```bash
   conda install -c conda-forge gdal
   pip install rasterio
   ```

2. **Windows with pre-built wheels**
   - Download: https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal
   - Match your Python version (e.g., `GDAL-3.7.1-cp310-cp310-win_amd64.whl` for Python 3.10)
   - Install: `pip install GDAL-3.7.1-cp310-cp310-win_amd64.whl`
   - Then: `pip install rasterio`

3. **Force reinstall**
   ```bash
   pip install --force-reinstall --no-cache-dir rasterio
   ```

---

#### Issue 2: "No module named 'tensorflow'"

**Symptoms:**
```
ModuleNotFoundError: No module named 'tensorflow'
```

**Solutions:**

1. **Install TensorFlow**
   ```bash
   pip install tensorflow
   # For GPU support
   pip install tensorflow[and-cuda]
   ```

2. **Verify installation**
   ```bash
   python -c "import tensorflow as tf; print(tf.__version__)"
   ```

3. **If version conflict**
   ```bash
   pip install --upgrade tensorflow
   ```

---

### Data Loading Issues

#### Issue 3: "No TIF files found"

**Symptoms:**
```
Found 0 TIF files
```

**Root Cause:** TIF files are not in the expected directory.

**Solutions:**

1. **Verify file location**
   ```bash
   # Check if files exist
   dir "Smog_Detection_Data_updated"  # Windows
   ls -la Smog_Detection_Data_updated/ # Linux/Mac
   ```

2. **Verify file extension**
   - Files must have `.tif` or `.tiff` extension
   - Check that files aren't named `.TIF` (case sensitive on Linux)

3. **Update Config.DATA_DIR**
   ```python
   # In smog_forecasting_system.py or notebook
   Config.DATA_DIR = Path("correct/path/to/tif/files")
   ```

4. **Validate file format**
   ```bash
   # Using GDAL
   gdalinfo your_file.tif
   # Should show: Driver: GTiff/GeoTIFF
   ```

---

#### Issue 4: "Error reading TIF file: xyz.tif"

**Symptoms:**
```
Error reading xyz.tif: ...
or
Could not open file
```

**Root Cause:** TIF file is corrupted or not in valid GeoTIFF format.

**Solutions:**

1. **Validate file with GDAL**
   ```bash
   gdalinfo problem_file.tif
   ```

2. **Check file size** (should be > 1 KB)
   ```bash
   ls -lh problem_file.tif
   ```

3. **Try converting the file**
   ```bash
   gdal_translate -of GTiff input.tif output_valid.tif
   ```

4. **Check with rasterio**
   ```python
   import rasterio
   with rasterio.open('file.tif') as src:
       print(src.profile)  # Should show driver='GTiff'
   ```

---

### Memory and GPU Issues

#### Issue 5: "CUDA out of memory"

**Symptoms:**
```
tensorflow.python.framework.errors_impl.ResourceExhaustedError
CUDA out of memory
```

**Root Cause:** Model, batch size, or image resolution is too large for GPU.

**Solutions (in order of impact):**

1. **Reduce batch size (Highest Impact)**
   ```python
   BATCH_SIZE = 4  # Instead of 8
   # Or even
   BATCH_SIZE = 2
   ```

2. **Reduce image resolution (Medium Impact)**
   ```python
   TARGET_HEIGHT = 128   # Instead of 256
   TARGET_WIDTH = 128
   ```

3. **Reduce sequence length (Medium Impact)**
   ```python
   SEQUENCE_LENGTH = 5   # Instead of 7
   ```

4. **Reduce model capacity (Medium Impact)**
   ```python
   CNN_FILTERS = [16, 32, 64, 128]   # Instead of [32, 64, 128, 256]
   LSTM_UNITS = [128, 64]             # Instead of [256, 128]
   DENSE_UNITS = 256                  # Instead of 512
   ```

5. **Enable memory growth**
   ```python
   import tensorflow as tf
   gpus = tf.config.list_physical_devices('GPU')
   for gpu in gpus:
       tf.config.experimental.set_memory_growth(gpu, True)
   ```

6. **Use CPU fallback**
   ```python
   import os
   os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU
   ```

---

#### Issue 6: "Insufficient memory (RAM)"

**Symptoms:**
```
MemoryError
or
Process terminated due to insufficient memory
```

**Root Cause:** Preprocessed data exceeds available RAM.

**Solutions:**

1. **Reduce number of files**
   - Start with 5-10 TIF files instead of all
   - Test pipeline works, then scale up

2. **Enable memory mapping**
   ```python
   # Use numpy memory mapped arrays
   all_images = np.memmap('temp_images.dat', dtype='float32', 
                          mode='w+', shape=(num_files, H, W, C))
   ```

3. **Process in batches**
   ```python
   # Don't load all files at once
   for batch in get_file_batches(tif_files, batch_size=5):
       preprocessed = preprocess_batch(batch)
       # Process and save
   ```

4. **Check available RAM**
   ```python
   import psutil
   available = psutil.virtual_memory().available
   print(f"Available RAM: {available / 1024**3:.2f} GB")
   ```

---

### Training Issues

#### Issue 7: "NaN loss after training starts"

**Symptoms:**
```
Epoch 1: loss = 0.5
Epoch 2: loss = 0.4
Epoch 3: loss = nan
```

**Root Cause:** Exploding gradients, bad data normalization, or learning rate too high.

**Solutions (in order):**

1. **Reduce learning rate significantly (Highest Impact)**
   ```python
   LEARNING_RATE = 0.0001  # Instead of 0.001
   ```

2. **Check data normalization**
   ```python
   # Should be in [0, 1] range
   print(f"Data min: {all_images.min()}, max: {all_images.max()}")
   assert 0 <= all_images.min() <= 1
   assert 0 <= all_images.max() <= 1
   ```

3. **Add gradient clipping**
   ```python
   optimizer = keras.optimizers.Adam(
       learning_rate=0.001,
       clipvalue=1.0,
       clipnorm=1.0
   )
   ```

4. **Reduce batch size**
   ```python
   BATCH_SIZE = 4  # Smaller batches = more stable
   ```

5. **Increase dropout**
   ```python
   DROPOUT_RATE = 0.6  # More regularization
   ```

6. **Verify input data has no NaN/Inf**
   ```python
   assert not np.any(np.isnan(all_images))
   assert not np.any(np.isinf(all_images))
   ```

---

#### Issue 8: "Training loss not decreasing (plateau)"

**Symptoms:**
```
Epoch 10: loss = 0.35 - val_loss = 0.36
Epoch 20: loss = 0.35 - val_loss = 0.36  (no improvement)
```

**Root Cause:** Model stuck at local minimum, learning rate too low, or insufficient training data.

**Solutions (in order):**

1. **Increase learning rate**
   ```python
   LEARNING_RATE = 0.005  # Or use learning rate schedule
   ```

2. **Reduce batch size** (adds noise, helps escape minima)
   ```python
   BATCH_SIZE = 4
   ```

3. **Add more training data** (collect more TIF files)

4. **Increase model capacity**
   ```python
   CNN_FILTERS = [64, 128, 256, 512]
   LSTM_UNITS = [512, 256]
   ```

5. **Implement cyclic learning rates**
   ```python
   # Use LambdaCallback for learning rate cycling
   ```

---

#### Issue 9: "Overfitting (val_loss > 1.5 × train_loss)"

**Symptoms:**
```
Epoch 10: loss = 0.05 - val_loss = 0.15
Epoch 20: loss = 0.02 - val_loss = 0.20
```

**Root Cause:** Model too complex for available data.

**Solutions (in order):**

1. **Increase dropout rate (Highest Impact)**
   ```python
   DROPOUT_RATE = 0.6  # Instead of 0.4
   ```

2. **Increase L2 regularization (Medium Impact)**
   ```python
   L2_REGULARIZATION = 0.01  # Instead of 0.001
   ```

3. **Reduce model capacity**
   ```python
   CNN_FILTERS = [16, 32, 64, 128]
   LSTM_UNITS = [128, 64]
   DENSE_UNITS = 256
   ```

4. **Collect more training data**

5. **Implement data augmentation**

6. **Reduce sequence length**
   ```python
   SEQUENCE_LENGTH = 5  # Less input complexity
   ```

---

### Prediction/Inference Issues

#### Issue 10: "Model predictions are all zeros or ones"

**Symptoms:**
```
Forecast output: all values ≈ 0.0 or all ≈ 1.0
```

**Root Cause:** Data normalization issue or model trained incorrectly.

**Solutions:**

1. **Verify data normalization**
   ```python
   # Input should be in [0, 1] range
   print(f"Preprocessed data range: [{all_images.min()}, {all_images.max()}]")
   assert 0 <= all_images.min() and all_images.max() <= 1
   ```

2. **Check sigmoid activation**
   ```python
   # Model uses sigmoid in output, which produces [0, 1]
   # If your data is in different range, adjust or remove sigmoid
   ```

3. **Verify input shape**
   ```python
   print(f"Model input shape: {model.input_shape}")
   print(f"Your data shape: {input_sequence.shape}")
   # Should match exactly
   ```

4. **Check model was trained**
   ```python
   # Ensure best_model.h5 was created during training
   import os
   assert os.path.exists('outputs/models/best_model.h5')
   ```

---

#### Issue 11: "Prediction shape mismatch"

**Symptoms:**
```
ValueError: operands could not be broadcast together with shapes ...
```

**Root Cause:** Input or output shape doesn't match model expectations.

**Solutions:**

1. **Verify model input/output shapes**
   ```python
   print(f"Input shape: {model.input_shape}")
   print(f"Output shape: {model.output_shape}")
   # Input: (None, 7, 256, 256, 1)
   # Output: (None, 3, 256, 256, 1)
   ```

2. **Check input data shape before prediction**
   ```python
   input_seq = np.array(...)
   print(f"Input array shape: {input_seq.shape}")
   # Should be (1, 7, 256, 256, 1) for batch_size=1
   ```

3. **Add batch dimension if missing**
   ```python
   if input_seq.ndim == 4:  # Missing batch dimension
       input_seq = np.expand_dims(input_seq, axis=0)
   ```

4. **Verify image preprocessing output**
   ```python
   test_image = load_and_preprocess_tif('file.tif')
   print(f"Preprocessed image shape: {test_image.shape}")
   # Should be (256, 256, 1) or (256, 256, C)
   ```

---

### Output and File Issues

#### Issue 12: "Permission denied when saving outputs"

**Symptoms:**
```
PermissionError: [Errno 13] Permission denied: 'outputs/...'
```

**Root Cause:** No write permissions to output directory.

**Solutions:**

1. **Check directory permissions**
   ```bash
   # Linux/Mac
   ls -ld outputs/
   # Should show rwx for user
   ```

2. **Create output directory manually**
   ```bash
   mkdir -p outputs/models
   mkdir -p outputs/plots
   ```

3. **Change ownership**
   ```bash
   # Linux/Mac
   chown -R $USER outputs/
   ```

4. **Run as administrator** (Windows)
   - Right-click Python interpreter → "Run as administrator"

---

#### Issue 13: "Model file corrupted or not found"

**Symptoms:**
```
OSError: Unable to open file (truncated?)
or
FileNotFoundError: [Errno 2] No such file or directory
```

**Root Cause:** Model checkpoint save failed or file deleted.

**Solutions:**

1. **Check file exists and is valid**
   ```bash
   ls -lh outputs/models/best_model.h5
   # Should be > 1 MB
   ```

2. **Verify model was saved during training**
   - Check console for "Epoch X: val_loss improved"
   - Look for "best_model.h5" in output

3. **Retrain model**
   ```python
   # Run training again, it will overwrite
   history = model.fit(...)
   ```

4. **Check disk space**
   ```bash
   # Linux/Mac
   df -h
   # Windows PowerShell
   Get-PSDrive C
   ```

---

## Diagnostic Commands

### Check GPU Status
```python
import tensorflow as tf

# List available GPUs
print("GPUs available:", tf.config.list_physical_devices('GPU'))

# Check CUDA version
print("CUDA Version:", tf.sysconfig.get_build_info()['cuda_version'])

# Test GPU computation
try:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        c = tf.matmul(a, b)
    print("✓ GPU computation successful")
except:
    print("✗ GPU computation failed")
```

### Check Data Integrity
```python
import numpy as np
import rasterio

# Validate single TIF file
file_path = 'Smog_Detection_Data_updated/file.tif'
with rasterio.open(file_path) as src:
    data = src.read()
    print(f"Shape: {data.shape}")
    print(f"Data Type: {data.dtype}")
    print(f"Min/Max: {np.nanmin(data)}, {np.nanmax(data)}")
    print(f"NaN Count: {np.sum(np.isnan(data))}")
    print(f"CRS: {src.crs}")
```

### Check System Resources
```python
import psutil

# Memory
mem = psutil.virtual_memory()
print(f"Total RAM: {mem.total / 1024**3:.2f} GB")
print(f"Available: {mem.available / 1024**3:.2f} GB")
print(f"Used: {mem.used / 1024**3:.2f} GB")

# CPU
print(f"CPU Cores: {psutil.cpu_count()}")
print(f"CPU Usage: {psutil.cpu_percent()}%")

# Disk
disk = psutil.disk_usage('.')
print(f"Disk Space: {disk.free / 1024**3:.2f} GB available")
```

### Monitor Training
```python
# Add this callback for detailed monitoring
class MonitorCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if epoch % 5 == 0:
            loss_ratio = logs['val_loss'] / logs['loss']
            print(f"Epoch {epoch}: Loss Ratio = {loss_ratio:.3f}")
            if loss_ratio > 2.0:
                print("  ⚠️ Warning: Large gap between train and val loss")

# Use in training
model.fit(..., callbacks=[MonitorCallback(), ...])
```

---

## FAQ

### Q: How many TIF files do I need?
**A:** Minimum 10-15 files for testing, 50+ for reasonable results, 100+ for production.

### Q: What should the image resolution be?
**A:** Start with 256×256. Use 128×128 for faster training on limited resources, 512×512 for maximum detail (if memory allows).

### Q: Can I use different image sizes?
**A:** Yes, but adjust `TARGET_HEIGHT` and `TARGET_WIDTH` in Config. All images will be resized to this.

### Q: What if my TIF files have multiple bands?
**A:** The code handles multi-band files automatically. The number of channels is detected from the data.

### Q: How long should training take?
**A:** Depends on hardware:
- CPU only: 30min-2h for 10 epochs
- GPU (4GB): 5-10min for 10 epochs
- GPU (16GB): 2-3min for 10 epochs

### Q: Can I stop training and resume?
**A:** Yes, saves are made automatically. Use model checkpointing to save intermediate states.

### Q: What if predictions don't look right?
**A:** Common causes:
1. Insufficient training data
2. Data normalization issues
3. Model not fully trained (increase epochs)
4. Wrong input sequence used

### Q: How do I improve forecast accuracy?
**A:** Try (in order):
1. Collect more training data
2. Train for more epochs
3. Adjust hyperparameters (LR, dropout, batch size)
4. Use ensemble methods
5. Add auxiliary features

### Q: Can I use this for other satellite data?
**A:** Yes! The code is general. Any GeoTIFF satellite data works. Just ensure:
- Files are in GeoTIFF format
- Same data type/CRS (or normalize appropriately)
- Temporal sequence makes sense

### Q: How do I deploy this model?
**A:** Save model and create inference API:
```python
from flask import Flask, request
app = Flask(__name__)

model = keras.models.load_model('best_model.h5')

@app.route('/predict', methods=['POST'])
def predict():
    # Load input data, preprocess, predict
    return prediction_json
```

---

## Getting Help

1. **Check logs**: `outputs/smog_forecasting.log`
2. **Review README.md** for detailed documentation
3. **Check ADVANCED_TUNING.md** for hyperparameter help
4. **Verify data**: Use diagnostic commands above
5. **Search error message**: Most TensorFlow/rasterio errors have solutions online

---

**Last Updated**: December 7, 2025
