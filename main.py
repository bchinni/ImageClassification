"""
Main training script for image classification
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils.np_utils import to_categorical
import argparse

from config import Config
from data_loader import DataLoader
from model_builder import ModelBuilder
from visualizer import Visualizer


def main(args):
    # Initialize configuration
    config = Config()
    
    # Override config with command line arguments if provided
    if args.image_size:
        config.IMAGE_SIZE = args.image_size
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    
    # Create output directories
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
    
    # Initialize components
    data_loader = DataLoader(config)
    model_builder = ModelBuilder(config)
    visualizer = Visualizer(config)
    
    print("="*50)
    print("LOADING DATA")
    print("="*50)
    
    # Load and prepare data
    metadata_path = os.path.join(config.DATA_DIR, config.METADATA_FILE)
    df = data_loader.load_metadata(metadata_path)
    
    # Encode labels
    df = data_loader.encode_labels(config.LABEL_COLUMN)
    
    # Visualize data distribution
    print("\nVisualizing data distribution...")
    visualizer.plot_data_distribution(
        df,
        label_column=config.LABEL_COLUMN,
        save_path=os.path.join(config.PLOTS_DIR, 'data_distribution.png')
    )
    
    # Balance dataset
    if config.BALANCE_DATA:
        print("\nBalancing dataset...")
        df = data_loader.balance_dataset()
    
    # Load images
    image_dir = os.path.join(config.DATA_DIR, config.IMAGE_DIR)
    df = data_loader.load_images(image_dir, config.IMAGE_ID_COLUMN)
    
    # Visualize sample images
    print("\nVisualizing sample images...")
    visualizer.plot_sample_images(
        df,
        label_column=config.LABEL_COLUMN,
        save_path=os.path.join(config.PLOTS_DIR, 'sample_images.png')
    )
    
    # Prepare data for training
    X, Y = data_loader.prepare_data()
    Y_cat = to_categorical(Y, num_classes=config.NUM_CLASSES)
    
    # Split data
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y_cat,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    
    print(f"\nTraining set: {x_train.shape[0]} samples")
    print(f"Test set: {x_test.shape[0]} samples")
    
    print("\n" + "="*50)
    print("BUILDING MODEL")
    print("="*50)
    
    # Build model
    model = model_builder.build_model()
    
    print("\n" + "="*50)
    print("TRAINING MODEL")
    print("="*50)
    
    # Train model
    history = model.fit(
        x_train, y_train,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        validation_data=(x_test, y_test),
        verbose=2
    )
    
    # Evaluate model
    print("\n" + "="*50)
    print("EVALUATION")
    print("="*50)
    
    score = model.evaluate(x_test, y_test, verbose=0)
    print(f'Test Loss: {score[0]:.4f}')
    print(f'Test Accuracy: {score[1]:.4f}')
    
    # Save model
    model.save(config.MODEL_SAVE_PATH)
    print(f"\nModel saved to {config.MODEL_SAVE_PATH}")
    
    # Plot training history
    print("\nPlotting training history...")
    visualizer.plot_training_history(
        history,
        save_path=os.path.join(config.PLOTS_DIR, 'training_history.png')
    )
    
    # Generate predictions
    print("\nGenerating predictions...")
    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Get class names
    le = data_loader.get_label_encoder()
    class_names = le.classes_
    
    # Plot confusion matrix
    print("Plotting confusion matrix...")
    cm = visualizer.plot_confusion_matrix(
        y_true, y_pred_classes,
        class_names=class_names,
        save_path=os.path.join(config.PLOTS_DIR, 'confusion_matrix.png')
    )
    
    # Plot misclassification rate
    print("Plotting misclassification rate...")
    visualizer.plot_misclassification_rate(
        cm,
        class_names=class_names,
        save_path=os.path.join(config.PLOTS_DIR, 'misclassification_rate.png')
    )
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    print(f"Results saved to: {config.RESULTS_DIR}")
    print(f"Plots saved to: {config.PLOTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train image classification model')
    parser.add_argument('--image-size', type=int, help='Image size (default from config)')
    parser.add_argument('--epochs', type=int, help='Number of epochs (default from config)')
    parser.add_argument('--batch-size', type=int, help='Batch size (default from config)')
    
    args = parser.parse_args()
    main(args)