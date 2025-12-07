# Image Classification Framework

A framework for multi-class image classification using deep learning. 

## Features

- **Modular Architecture**: Separate modules for data loading, model building, and visualization
- **Multiple Model Support**: Custom CNN, MobileNet, and VGG16 architectures
- **Data Balancing**: Automatic class balancing through resampling
- **Comprehensive Visualization**: Data distribution, training metrics, confusion matrices
- **Easy Configuration**: Centralized config file for all parameters
- **Command-line Interface**: Override config parameters via CLI arguments

## Project Structure

```
├── config.py              # Configuration parameters
├── data_loader.py         # Data loading and preprocessing
├── model_builder.py       # Model architecture definitions
├── visualizer.py          # Visualization utilities
├── main.py                # Main training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Data directory
│   ├── metadata.csv      # Dataset metadata
│   └── images/           # Image files
├── models/               # Saved models
├── plots/                # Generated plots
└── results/              # Training results
```

## Installation

Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Your Data

Organize your data as follows:
- Place your metadata CSV in `data/metadata.csv`
- Place images in `data/images/` (supports subdirectories)

Your metadata CSV should contain:
- `image_id`: Unique identifier matching image filenames (without extension)
- `dx`: Label/class name
- Optional: `sex`, `age`, `localization` for additional analysis

### 2. Configure Parameters

Edit `config.py` to match your dataset:

```python
# Update these for your dataset
NUM_CLASSES = 7  # Number of classes
LABEL_COLUMN = 'dx'  # Column name containing labels
IMAGE_ID_COLUMN = 'image_id'  # Column name with image IDs
```

### 3. Train the Model

Run the training script:

```bash
python main.py
```

Or with custom parameters:

```bash
python main.py --epochs 100 --batch-size 32 --image-size 64
```

## Configuration Options

Key parameters in `config.py`:

### Data Parameters
- `IMAGE_SIZE`: Input image dimensions (default: 32)
- `BALANCE_DATA`: Whether to balance classes (default: True)
- `SAMPLES_PER_CLASS`: Samples per class after balancing (default: 500)

### Model Parameters
- `MODEL_TYPE`: 'custom_cnn', 'mobilenet', or 'vgg16'
- `NUM_CLASSES`: Number of output classes

### Training Parameters
- `EPOCHS`: Training epochs (default: 50)
- `BATCH_SIZE`: Batch size (default: 16)
- `TEST_SIZE`: Test set proportion (default: 0.25)
- `OPTIMIZER`: Optimizer to use (default: 'Adam')

## Customization

### Adding a New Model Architecture

Edit `model_builder.py`:

```python
def build_your_model(self):
    model = Sequential()
    # Add your layers here
    return model
```

Then update the `build_model()` method to include your model.

### Custom Data Preprocessing

Modify `data_loader.py` to add custom preprocessing steps:

```python
def custom_preprocess(self, df):
    # Your preprocessing code
    return df
```

### Additional Visualizations

Add new visualization methods to `visualizer.py`:

```python
def plot_custom_metric(self, data, save_path=None):
    # Your plotting code
    pass
```

## Output

The framework generates:

### Plots (in `plots/`)
- `data_distribution.png`: Dataset statistics
- `sample_images.png`: Sample images from each class
- `training_history.png`: Loss and accuracy curves
- `confusion_matrix.png`: Classification confusion matrix
- `misclassification_rate.png`: Error rates by class

### Models (in `models/`)
- `trained_model.h5`: Trained Keras model

## Example: Adapting to a New Dataset

To use with a different dataset (e.g., flowers, animals):

1. Update `config.py`:
```python
NUM_CLASSES = 5  # e.g., 5 flower types
LABEL_COLUMN = 'species'
IMAGE_ID_COLUMN = 'flower_id'
```

2. Ensure your CSV has the required columns
3. Run `python main.py`

## Performance Tips

- **Small images**: Use `IMAGE_SIZE=32` for faster training
- **Large dataset**: Disable balancing if classes are already balanced
- **Transfer learning**: Use 'mobilenet' or 'vgg16' for better results with small datasets
- **Data augmentation**: Implement in `data_loader.py` for improved performance

## Troubleshooting

**Out of Memory Error**
- Reduce `BATCH_SIZE`
- Reduce `IMAGE_SIZE`
- Use a simpler model

**Low Accuracy**
- Increase `EPOCHS`
- Try transfer learning (mobilenet/vgg16)
- Check data quality and balance
- Increase `IMAGE_SIZE`

**Images Not Loading**
- Verify image paths in metadata CSV
- Check image file extensions (.jpg supported)
- Ensure `IMAGE_DIR` is correct



## Acknowledgments
Bhattiprolu, S. (2023). python_for_microscopists. GitHub. https://github.com/bnsreenu/python_for_microscopists/