"""
Configuration file for image classification project
"""

class Config:
    # Data paths
    DATA_DIR = 'data'
    METADATA_FILE = 'metadata.csv'
    IMAGE_DIR = 'images'
    
    # Image parameters
    IMAGE_SIZE = 32
    IMAGE_CHANNELS = 3
    
    # Data preprocessing
    BALANCE_DATA = True
    SAMPLES_PER_CLASS = 500
    RANDOM_STATE = 42
    
    # Model parameters
    MODEL_TYPE = 'custom_cnn'  # Options: 'custom_cnn', 'mobilenet', 'vgg16'
    NUM_CLASSES = 7
    
    # Training parameters
    TEST_SIZE = 0.25
    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 0.001
    OPTIMIZER = 'Adam'
    
    # Model architecture (for custom CNN)
    CONV_LAYERS = [
        {'filters': 256, 'kernel_size': (3, 3), 'activation': 'relu'},
        {'filters': 128, 'kernel_size': (3, 3), 'activation': 'relu'},
        {'filters': 64, 'kernel_size': (3, 3), 'activation': 'relu'}
    ]
    DROPOUT_RATE = 0.3
    DENSE_UNITS = 32
    
    # Output paths
    MODEL_SAVE_PATH = 'models/trained_model.h5'
    RESULTS_DIR = 'results'
    PLOTS_DIR = 'plots'
    
    # Column names (customizable based on your dataset)
    LABEL_COLUMN = 'dx'
    IMAGE_ID_COLUMN = 'image_id'
    METADATA_COLUMNS = ['sex', 'age', 'localization']