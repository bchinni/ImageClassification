"""
Visualization module for data analysis and results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from sklearn.metrics import confusion_matrix
import os


class Visualizer:
    def __init__(self, config):
        self.config = config
        
    def plot_data_distribution(self, df, label_column='dx', save_path=None):
        """Plot distribution of data across different features"""
        fig = plt.figure(figsize=(12, 8))
        
        # Cell type distribution
        ax1 = fig.add_subplot(221)
        df[label_column].value_counts().plot(kind='bar', ax=ax1)
        ax1.set_ylabel('Count')
        ax1.set_title('Cell Type Distribution')
        
        # Sex distribution
        if 'sex' in df.columns:
            ax2 = fig.add_subplot(222)
            df['sex'].value_counts().plot(kind='bar', ax=ax2)
            ax2.set_ylabel('Count')
            ax2.set_title('Sex Distribution')
        
        # Localization distribution
        if 'localization' in df.columns:
            ax3 = fig.add_subplot(223)
            df['localization'].value_counts().plot(kind='bar', ax=ax3)
            ax3.set_ylabel('Count')
            ax3.set_title('Localization Distribution')
        
        # Age distribution
        if 'age' in df.columns:
            ax4 = fig.add_subplot(224)
            sample_age = df[df['age'].notna()]
            if len(sample_age) > 0:
                sns.distplot(sample_age['age'], fit=stats.norm, color='red', ax=ax4)
                ax4.set_title('Age Distribution')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_sample_images(self, df, label_column='dx', n_samples=5, save_path=None):
        """Plot sample images from each class"""
        unique_classes = df[label_column].unique()
        n_classes = len(unique_classes)
        
        fig, axes = plt.subplots(n_classes, n_samples, figsize=(4*n_samples, 3*n_classes))
        
        for idx, (class_name, class_rows) in enumerate(df.groupby(label_column)):
            if n_classes == 1:
                row_axes = [axes]
            else:
                row_axes = axes[idx] if n_classes > 1 else axes
                
            row_axes[0].set_ylabel(class_name, size=12)
            
            samples = class_rows.sample(min(n_samples, len(class_rows)), random_state=1234)
            
            for col_idx, (_, row) in enumerate(samples.iterrows()):
                if col_idx < n_samples:
                    row_axes[col_idx].imshow(row['image'])
                    row_axes[col_idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self, history, save_path=None):
        """Plot training and validation metrics"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        epochs = range(1, len(loss) + 1)
        
        ax1.plot(epochs, loss, 'b-', label='Training loss', linewidth=2)
        ax1.plot(epochs, val_loss, 'r-', label='Validation loss', linewidth=2)
        ax1.set_title('Training and Validation Loss', fontsize=14)
        ax1.set_xlabel('Epochs', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        acc = history.history['acc']
        val_acc = history.history['val_acc']
        
        ax2.plot(epochs, acc, 'b-', label='Training accuracy', linewidth=2)
        ax2.plot(epochs, val_acc, 'r-', label='Validation accuracy', linewidth=2)
        ax2.set_title('Training and Validation Accuracy', fontsize=14)
        ax2.set_xlabel('Epochs', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.set(font_scale=1.2)
        sns.heatmap(cm, annot=True, fmt='d', linewidths=.5, ax=ax, cmap='Blues')
        
        if class_names:
            ax.set_xticklabels(class_names, rotation=45, ha='right')
            ax.set_yticklabels(class_names, rotation=0)
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_misclassification_rate(self, cm, class_names=None, save_path=None):
        """Plot fraction of incorrect predictions per class"""
        incorr_fraction = 1 - np.diag(cm) / np.sum(cm, axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(np.arange(len(incorr_fraction)), incorr_fraction, color='coral')
        
        ax.set_xlabel('True Label', fontsize=12)
        ax.set_ylabel('Fraction of Incorrect Predictions', fontsize=12)
        ax.set_title('Misclassification Rate by Class', fontsize=14)
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        
        if class_names:
            ax.set_xticks(np.arange(len(class_names)))
            ax.set_xticklabels(class_names, rotation=45, ha='right')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, incorr_fraction)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2%}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()