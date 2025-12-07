"""
Data loading and preprocessing module
"""

import os
import numpy as np
import pandas as pd
from glob import glob
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.le = LabelEncoder()
        self.df = None
        
    def load_metadata(self, metadata_path):
        """Load metadata CSV file"""
        self.df = pd.read_csv(metadata_path)
        print(f"Loaded {len(self.df)} records from metadata")
        return self.df
    
    def encode_labels(self, label_column):
        """Encode text labels to numeric values"""
        self.le.fit(self.df[label_column])
        self.df['label'] = self.le.transform(self.df[label_column])
        print(f"Classes: {list(self.le.classes_)}")
        return self.df
    
    def balance_dataset(self, n_samples=None):
        """Balance dataset by resampling each class"""
        if n_samples is None:
            n_samples = self.config.SAMPLES_PER_CLASS
            
        balanced_dfs = []
        unique_labels = self.df['label'].unique()
        
        for label in unique_labels:
            df_class = self.df[self.df['label'] == label]
            df_balanced = resample(
                df_class,
                replace=True,
                n_samples=n_samples,
                random_state=self.config.RANDOM_STATE
            )
            balanced_dfs.append(df_balanced)
        
        self.df = pd.concat(balanced_dfs, ignore_index=True)
        print(f"\nBalanced dataset distribution:")
        print(self.df['label'].value_counts().sort_index())
        return self.df
    
    def load_images(self, image_dir, image_id_column):
        """Load images based on image IDs"""
        # Create image path mapping
        image_path = {
            os.path.splitext(os.path.basename(x))[0]: x
            for x in glob(os.path.join(image_dir, '*', '*.jpg'))
        }
        
        # Add image paths to dataframe
        self.df['path'] = self.df[image_id_column].map(image_path.get)
        
        # Load and resize images
        print("Loading images...")
        self.df['image'] = self.df['path'].map(
            lambda x: np.asarray(
                Image.open(x).resize(
                    (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
                )
            ) if x is not None else None
        )
        
        # Remove rows with missing images
        self.df = self.df.dropna(subset=['image'])
        print(f"Loaded {len(self.df)} images successfully")
        return self.df
    
    def prepare_data(self):
        """Convert images to numpy array and normalize"""
        X = np.asarray(self.df['image'].tolist())
        X = X / 255.0  # Normalize to 0-1
        Y = self.df['label'].values
        
        print(f"Data shape: X={X.shape}, Y={Y.shape}")
        return X, Y
    
    def get_label_encoder(self):
        """Return the label encoder"""
        return self.le