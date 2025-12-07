"""
Prediction script for inference on new images
"""

import os
import numpy as np
from PIL import Image
import argparse
from keras.models import load_model
import pickle

from config import Config


class Predictor:
    def __init__(self, model_path, label_encoder_path=None):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to trained model (.h5 file)
            label_encoder_path: Path to label encoder (optional)
        """
        self.config = Config()
        self.model = load_model(model_path)
        self.label_encoder = None
        
        if label_encoder_path and os.path.exists(label_encoder_path):
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
    
    def preprocess_image(self, image_path):
        """
        Preprocess a single image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        img = Image.open(image_path)
        img = img.resize((self.config.IMAGE_SIZE, self.config.IMAGE_SIZE))
        img_array = np.asarray(img)
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    
    def predict(self, image_path, top_k=3):
        """
        Predict class for a single image
        
        Args:
            image_path: Path to image file
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with predictions
        """
        # Preprocess image
        img_array = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Get top k predictions
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        top_probs = predictions[top_indices]
        
        results = {
            'image_path': image_path,
            'predictions': []
        }
        
        for idx, prob in zip(top_indices, top_probs):
            if self.label_encoder:
                class_name = self.label_encoder.classes_[idx]
            else:
                class_name = f"Class {idx}"
            
            results['predictions'].append({
                'class': class_name,
                'confidence': float(prob)
            })
        
        return results
    
    def predict_batch(self, image_paths, top_k=3):
        """
        Predict classes for multiple images
        
        Args:
            image_paths: List of image paths
            top_k: Number of top predictions to return
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path, top_k)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Make predictions on images')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (.h5 file)')
    parser.add_argument('--image', type=str,
                       help='Path to single image')
    parser.add_argument('--image-dir', type=str,
                       help='Path to directory of images')
    parser.add_argument('--label-encoder', type=str,
                       help='Path to label encoder pickle file')
    parser.add_argument('--top-k', type=int, default=3,
                       help='Number of top predictions to show')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = Predictor(args.model, args.label_encoder)
    
    # Make predictions
    if args.image:
        # Single image prediction
        result = predictor.predict(args.image, args.top_k)
        print(f"\nPredictions for: {result['image_path']}")
        print("-" * 50)
        for pred in result['predictions']:
            print(f"{pred['class']}: {pred['confidence']:.2%}")
    
    elif args.image_dir:
        # Batch prediction
        image_files = [
            os.path.join(args.image_dir, f)
            for f in os.listdir(args.image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        print(f"\nProcessing {len(image_files)} images...")
        results = predictor.predict_batch(image_files, args.top_k)
        
        # Display results
        for result in results:
            if 'error' in result:
                print(f"\nError for {result['image_path']}: {result['error']}")
            else:
                print(f"\n{os.path.basename(result['image_path'])}:")
                for pred in result['predictions']:
                    print(f"  {pred['class']}: {pred['confidence']:.2%}")
    
    else:
        print("Please provide either --image or --image-dir")


if __name__ == "__main__":
    main()