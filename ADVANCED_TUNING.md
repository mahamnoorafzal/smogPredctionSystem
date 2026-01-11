# ADVANCED CONFIGURATION GUIDE

## Comprehensive Hyperparameter Tuning

This guide provides detailed explanations for each configuration parameter and recommendations for different scenarios.

## Configuration Classes

### Data Configuration

```python
# Temporal configuration
SEQUENCE_LENGTH = 7          # Input days for the model
FORECAST_DAYS = 3           # Days to predict ahead
# Recommendation: Increase SEQUENCE_LENGTH to 14 for more historical context
# FORECAST_DAYS > 5 becomes increasingly difficult (uncertainty grows)
```

#### Sequence Length Impact
- **Too short (3-5 days)**: Model misses seasonal patterns
- **Optimal (7-10 days)**: Balances pattern capture and GPU memory
- **Too long (>30 days)**: Increases computation, may miss short-term variability

```python
# Image dimensions
TARGET_HEIGHT = 256
TARGET_WIDTH = 256
# Options: 64, 128, 256, 512
# Smaller: Faster training, less detail
# Larger: More detail, higher memory usage
```

#### Image Resolution Impact
| Resolution | Memory Per Image | Training Speed | Detail Level |
|-----------|-----------------|-----------------|-------------|
| 128×128   | ~64 KB          | 5× faster      | Low         |
| 256×256   | ~256 KB         | Baseline       | Medium      |
| 512×512   | ~1 MB           | 5× slower      | High        |

```python
NORMALIZATION_METHOD = 'minmax'  # or 'standard'
# minmax: Preserves 0-1 range (better for images)
# standard: Zero mean, unit variance (better for mixed features)
```

### Model Architecture Configuration

```python
# CNN Spatial Feature Extractor
CNN_FILTERS = [32, 64, 128, 256]
# Each layer doubles the feature extraction capability
# More filters = more expressive but higher memory

CNN_FILTER_ALTERNATIVES = {
    'small': [16, 32, 64, 128],      # For small GPUs/datasets
    'medium': [32, 64, 128, 256],    # Balanced (DEFAULT)
    'large': [64, 128, 256, 512],    # For large GPUs
    'custom': [your_values_here]
}

# LSTM Temporal Sequence Modeling
LSTM_UNITS = [256, 128]
# Reduces dimensionality through layers
# First LSTM is deeper (more capacity), second is lighter
# Too large: Overfitting + slow training
# Too small: Underfitting, poor temporal modeling

LSTM_ALTERNATIVES = {
    'small': [128, 64],
    'medium': [256, 128],    # DEFAULT
    'large': [512, 256],
    'deep': [256, 128, 64]   # 3-layer (more sequential processing)
}

# Dense layers
DENSE_UNITS = 512
# Bottleneck layer before final output
# Higher: More complex transformations
# Lower: Faster, less parameters

# Dropout and Regularization
DROPOUT_RATE = 0.4
L2_REGULARIZATION = 0.001

DROPOUT_ALTERNATIVES = {
    'low': 0.2,      # If underfitting
    'medium': 0.4,   # DEFAULT
    'high': 0.6,     # If severe overfitting
}
```

### Training Configuration

```python
# Batch Size
BATCH_SIZE = 8
# Larger batches: Faster training, less noise
# Smaller batches: Better generalization, noisier gradient

BATCH_SIZE_RECOMMENDATIONS = {
    'GPU_2GB': 4,
    'GPU_4GB': 8,
    'GPU_8GB': 16,
    'GPU_16GB': 32,
    'CPU_only': 2,
}

# Learning Rate
LEARNING_RATE = 0.001
# Higher: Faster convergence, risk of divergence
# Lower: Slower, more stable

LEARNING_RATE_STRATEGIES = {
    'aggressive': 0.01,      # Fast models, small datasets
    'standard': 0.001,       # DEFAULT
    'conservative': 0.0001,  # If loss oscillates
    'adaptive': 'Use ReduceLROnPlateau'
}

# Epochs
EPOCHS = 100
# With early stopping, 50-200 is typical
# Longer training generally improves performance

# Early Stopping
EARLY_STOPPING_PATIENCE = 20
# Stops if val_loss doesn't improve for N epochs
# Too low (5): Stops too early, underfitting
# Too high (50): Long training, possible overfitting

# Learning Rate Reduction
LR_REDUCE_PATIENCE = 5
LR_REDUCE_FACTOR = 0.5
# Reduces learning rate when progress stalls
# Helps escape local minima
```

## Tuning Strategies

### Strategy 1: For Limited GPU Memory
```python
# Reduce computational load
BATCH_SIZE = 4                    # Reduce batch
SEQUENCE_LENGTH = 5               # Shorter sequences
TARGET_HEIGHT = 128               # Smaller images
TARGET_WIDTH = 128
CNN_FILTERS = [16, 32, 64, 128]  # Fewer filters
LSTM_UNITS = [128, 64]            # Smaller LSTM
DENSE_UNITS = 256                 # Smaller dense
DROPOUT_RATE = 0.3                # Reduced dropout
```

### Strategy 2: For Maximum Accuracy
```python
# Increase model capacity
BATCH_SIZE = 32                   # Larger batches
SEQUENCE_LENGTH = 14              # Longer context
TARGET_HEIGHT = 512               # Higher resolution
TARGET_WIDTH = 512
CNN_FILTERS = [64, 128, 256, 512] # More filters
LSTM_UNITS = [512, 256]           # Larger LSTM
DENSE_UNITS = 1024                # Larger dense
DROPOUT_RATE = 0.5                # Moderate dropout
EPOCHS = 200                      # Longer training
```

### Strategy 3: For Fast Training
```python
# Minimize computational cost
BATCH_SIZE = 16                   # Larger batches
SEQUENCE_LENGTH = 5               # Short sequences
TARGET_HEIGHT = 64                # Small images
TARGET_WIDTH = 64
CNN_FILTERS = [16, 32, 64, 128]  # Fewer filters
LSTM_UNITS = [64, 32]             # Smaller LSTM
DENSE_UNITS = 128                 # Small dense
LEARNING_RATE = 0.01              # Higher LR for convergence
EARLY_STOPPING_PATIENCE = 10      # Stop early
```

### Strategy 4: For Small Datasets (<50 sequences)
```python
# Prevent overfitting with limited data
DROPOUT_RATE = 0.6                # High dropout
L2_REGULARIZATION = 0.01          # Strong L2
BATCH_SIZE = 2                    # Small batches
CNN_FILTERS = [16, 32, 64, 128]  # Fewer parameters
LSTM_UNITS = [128, 64]            # Smaller model
VALIDATION_SPLIT = 0.3            # More validation data
EARLY_STOPPING_PATIENCE = 15      # Stop if overfitting
```

### Strategy 5: For Large Datasets (>500 sequences)
```python
# Leverage data with larger models
DROPOUT_RATE = 0.3                # Lower dropout
L2_REGULARIZATION = 0.0001        # Reduced L2
BATCH_SIZE = 32                   # Larger batches
CNN_FILTERS = [64, 128, 256, 512] # More filters
LSTM_UNITS = [512, 256]           # Larger LSTM
EPOCHS = 300                      # Longer training
VALIDATION_SPLIT = 0.1            # Less validation data
```

## Performance Optimization Tips

### 1. GPU Optimization
```python
# Enable mixed precision training (30% faster)
import tensorflow as tf
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

# Enable XLA compilation (10-20% faster)
import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=true'

# Allow GPU memory growth (prevents OOM)
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### 2. Data Pipeline Optimization
```python
# Prefetch for better GPU utilization
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

# Cache preprocessed data
train_dataset = train_dataset.cache()
```

### 3. Model Optimization
```python
# Use gradient accumulation for larger effective batch size
def train_step(model, x, y):
    with tf.GradientTape() as tape:
        y_pred = model(x)
        loss = model.loss(y, y_pred)
    gradients = tape.gradient(loss, model.trainable_variables)
    model.optimizer.apply_gradients(
        zip(gradients, model.trainable_variables)
    )
    return loss
```

## Diagnosis and Debugging

### Check for Overfitting
```python
# Compare metrics:
if val_loss > train_loss * 1.5:
    print("❌ Severe overfitting detected!")
    # Solutions:
    # 1. Increase dropout_rate
    # 2. Increase L2_regularization  
    # 3. Reduce model capacity
    # 4. Collect more training data
    
if val_loss <= train_loss * 1.2:
    print("✓ Healthy gap (normal)")
```

### Check for Underfitting
```python
# Both train and val loss are high
if train_loss > 0.3:  # Depends on your data
    print("❌ Underfitting detected!")
    # Solutions:
    # 1. Increase model capacity (more filters/units)
    # 2. Decrease dropout/L2 regularization
    # 3. Increase learning rate
    # 4. Train for more epochs
    # 5. Increase sequence_length
```

### Monitor Learning
```python
# Add this callback for detailed monitoring
class DetailedMonitor(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        loss_ratio = logs['val_loss'] / logs['loss']
        improvement = logs['loss'] - logs.get('loss_prev', logs['loss'])
        
        if loss_ratio > 1.3:
            print(f"⚠️  Epoch {epoch}: Diverging gap ({loss_ratio:.2f})")
        if improvement < 0.001:
            print(f"⚠️  Epoch {epoch}: Minimal improvement")
```

## Common Tuning Scenarios

### Scenario: "Model converges but validation loss plateaus"
```python
# Problem: Model gets stuck
# Solutions (in order):
1. Reduce LEARNING_RATE: 0.001 → 0.0005
2. Increase BATCH_SIZE: 8 → 16
3. Increase SEQUENCE_LENGTH: 7 → 10
4. Increase CNN_FILTERS: Add more capacity
5. Reduce EARLY_STOPPING_PATIENCE: 20 → 10 (let it train longer)
```

### Scenario: "NaN/Inf loss after few epochs"
```python
# Problem: Exploding gradients
# Solutions (in order):
1. Reduce LEARNING_RATE significantly: 0.001 → 0.0001
2. Reduce BATCH_SIZE: 8 → 4
3. Increase DROPOUT_RATE: 0.4 → 0.6
4. Add gradient clipping:
   optimizer = keras.optimizers.Adam(
       learning_rate=0.001,
       clipvalue=1.0,
       clipnorm=1.0
   )
```

### Scenario: "Training is too slow"
```python
# Problem: Computational bottleneck
# Solutions (in order):
1. Reduce TARGET_HEIGHT/WIDTH: 256 → 128
2. Reduce SEQUENCE_LENGTH: 7 → 5
3. Reduce CNN_FILTERS: [32,64,128,256] → [16,32,64,128]
4. Enable mixed precision training (see above)
5. Increase BATCH_SIZE if GPU memory allows
```

### Scenario: "Out of GPU memory"
```python
# Problem: Model too large for GPU
# Solutions (in order):
1. Reduce BATCH_SIZE: 8 → 4 → 2
2. Reduce SEQUENCE_LENGTH: 7 → 5
3. Reduce image dimensions: 256 → 128
4. Use gradient checkpointing (preserve memory)
```

## Advanced Techniques

### 1. Ensemble Methods
```python
# Train 5 models with different random seeds
ensemble_predictions = []
for seed in range(5):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    model = build_and_train_model()
    predictions = model.predict(X_val)
    ensemble_predictions.append(predictions)

# Average predictions
ensemble_forecast = np.mean(ensemble_predictions, axis=0)
ensemble_std = np.std(ensemble_predictions, axis=0)  # Uncertainty
```

### 2. Transfer Learning (if pre-trained weights available)
```python
# Load pre-trained CNN
pretrained_model = keras.applications.ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(256, 256, 3)
)
pretrained_model.trainable = False  # Freeze weights

# Add custom layers on top
x = keras.layers.GlobalAveragePooling2D()(pretrained_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
# ... continue with LSTM layers
```

### 3. Attention Mechanisms
```python
# Add attention before LSTM
attention = keras.layers.Attention()([lstm_output, lstm_output])
# Helps model focus on important time steps
```

### 4. Cyclical Learning Rates
```python
def cyclic_lr_schedule(epoch):
    min_lr = 0.00001
    max_lr = 0.001
    cycle_length = 10
    cycle_frac = (epoch % cycle_length) / cycle_length
    return min_lr + (max_lr - min_lr) * (1 - abs(2*cycle_frac - 1))

lr_callback = keras.callbacks.LambdaCallback(
    on_epoch_begin=lambda epoch, logs: model.optimizer.lr.assign(
        cyclic_lr_schedule(epoch)
    )
)
```

## Configuration Presets

### Preset 1: Laptop CPU
```python
BATCH_SIZE = 1
SEQUENCE_LENGTH = 3
TARGET_HEIGHT = 128
TARGET_WIDTH = 128
CNN_FILTERS = [8, 16, 32, 64]
LSTM_UNITS = [64, 32]
DENSE_UNITS = 64
EPOCHS = 20
```

### Preset 2: Mid-range GPU (4GB)
```python
BATCH_SIZE = 4
SEQUENCE_LENGTH = 7
TARGET_HEIGHT = 256
TARGET_WIDTH = 256
CNN_FILTERS = [32, 64, 128, 256]
LSTM_UNITS = [256, 128]
DENSE_UNITS = 512
EPOCHS = 100
```

### Preset 3: High-end GPU (16GB+)
```python
BATCH_SIZE = 32
SEQUENCE_LENGTH = 14
TARGET_HEIGHT = 512
TARGET_WIDTH = 512
CNN_FILTERS = [64, 128, 256, 512]
LSTM_UNITS = [512, 256]
DENSE_UNITS = 1024
EPOCHS = 200
```

## Monitoring and Metrics

### Custom Metrics to Track
```python
class CustomMetrics(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        # Variance in validation metric
        val_loss_std = np.std(logs.get('val_loss', []))
        
        # Ratio of train to val loss
        loss_ratio = logs['val_loss'] / logs['loss']
        
        # Parameter count
        print(f"Epoch {epoch}: Loss Ratio = {loss_ratio:.3f}")
```

---

For more information, refer to:
- TensorFlow Optimization: https://www.tensorflow.org/guide/function
- Keras Tuning: https://keras.io/guides/tuning_guide/
