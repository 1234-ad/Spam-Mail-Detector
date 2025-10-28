"""
Main Spam Detection Application
Complete pipeline for spam detection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import TextPreprocessor
from feature_extraction import FeatureExtractor
from model_training import SpamClassifier, train_multiple_models, compare_models, plot_confusion_matrix


class SpamDetectorPipeline:
    """Complete pipeline for spam detection"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = None
        self.model = None
        self.data = None
        
    def load_data(self, filepath):
        """
        Load dataset from file
        
        Parameters:
        -----------
        filepath : str
            Path to the dataset file
        """
        print(f"Loading data from {filepath}...")
        
        # Try different encodings
        encodings = ['latin-1', 'utf-8', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                self.data = pd.read_csv(filepath, encoding=encoding)
                print(f"Successfully loaded data with {encoding} encoding")
                break
            except:
                continue
        
        if self.data is None:
            raise ValueError("Could not load data with any encoding")
        
        # If dataset has different column names, try to identify them
        if 'v1' in self.data.columns and 'v2' in self.data.columns:
            # SMS Spam Collection format
            self.data = self.data[['v1', 'v2']]
            self.data.columns = ['label', 'message']
        elif 'Category' in self.data.columns and 'Message' in self.data.columns:
            self.data.columns = ['label', 'message']
        
        print(f"Dataset shape: {self.data.shape}")
        print(f"Columns: {self.data.columns.tolist()}")
        
        return self.data
    
    def download_dataset(self):
        """Download SMS Spam Collection dataset"""
        import urllib.request
        import zipfile
        
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
        data_dir = "data"
        
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        zip_path = os.path.join(data_dir, "smsspamcollection.zip")
        
        if not os.path.exists(zip_path):
            print("Downloading SMS Spam Collection dataset...")
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete!")
        
        # Extract
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Read the data
        tsv_path = os.path.join(data_dir, "SMSSpamCollection")
        self.data = pd.read_csv(tsv_path, sep='\t', names=['label', 'message'])
        
        # Save as CSV
        csv_path = os.path.join(data_dir, "spam.csv")
        self.data.to_csv(csv_path, index=False)
        print(f"Dataset saved to {csv_path}")
        
        return self.data
    
    def explore_data(self):
        """Explore and visualize the dataset"""
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() or download_dataset() first.")
        
        print("\n" + "="*80)
        print("DATA EXPLORATION")
        print("="*80)
        
        # Basic info
        print(f"\nDataset shape: {self.data.shape}")
        print(f"\nFirst few rows:")
        print(self.data.head())
        
        print(f"\nData types:")
        print(self.data.dtypes)
        
        print(f"\nMissing values:")
        print(self.data.isnull().sum())
        
        # Label distribution
        print(f"\nLabel distribution:")
        print(self.data['label'].value_counts())
        print(f"\nLabel percentages:")
        print(self.data['label'].value_counts(normalize=True) * 100)
        
        # Message length statistics
        self.data['message_length'] = self.data['message'].apply(len)
        self.data['word_count'] = self.data['message'].apply(lambda x: len(str(x).split()))
        
        print(f"\nMessage length statistics:")
        print(self.data.groupby('label')['message_length'].describe())
        
        # Visualizations
        self._plot_distributions()
        
    def _plot_distributions(self):
        """Plot data distributions"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Label distribution
        self.data['label'].value_counts().plot(kind='bar', ax=axes[0, 0], color=['green', 'red'])
        axes[0, 0].set_title('Distribution of Labels')
        axes[0, 0].set_xlabel('Label')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=0)
        
        # Message length distribution
        self.data.boxplot(column='message_length', by='label', ax=axes[0, 1])
        axes[0, 1].set_title('Message Length by Label')
        axes[0, 1].set_xlabel('Label')
        axes[0, 1].set_ylabel('Message Length')
        
        # Word count distribution
        self.data.boxplot(column='word_count', by='label', ax=axes[1, 0])
        axes[1, 0].set_title('Word Count by Label')
        axes[1, 0].set_xlabel('Label')
        axes[1, 0].set_ylabel('Word Count')
        
        # Histogram of message lengths
        for label in self.data['label'].unique():
            subset = self.data[self.data['label'] == label]['message_length']
            axes[1, 1].hist(subset, alpha=0.6, label=label, bins=30)
        axes[1, 1].set_title('Message Length Distribution')
        axes[1, 1].set_xlabel('Message Length')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        
        plt.suptitle('')
        plt.tight_layout()
        plt.show()
    
    def preprocess_data(self):
        """Preprocess all messages"""
        if self.data is None:
            raise ValueError("No data loaded.")
        
        print("\nPreprocessing text data...")
        self.data['clean_message'] = self.data['message'].apply(self.preprocessor.preprocess)
        print("Preprocessing complete!")
        
        # Show examples
        print("\nPreprocessing examples:")
        for i in range(min(3, len(self.data))):
            print(f"\nOriginal: {self.data.iloc[i]['message']}")
            print(f"Cleaned: {self.data.iloc[i]['clean_message']}")
    
    def prepare_features(self, test_size=0.2, method='tfidf'):
        """
        Prepare features and split data
        
        Parameters:
        -----------
        test_size : float
            Proportion of test set
        method : str
            'bow' or 'tfidf'
        """
        if 'clean_message' not in self.data.columns:
            self.preprocess_data()
        
        print(f"\nPreparing features using {method.upper()}...")
        
        # Split data
        X = self.data['clean_message']
        y = self.data['label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        # Extract features
        self.feature_extractor = FeatureExtractor(method=method, max_features=3000)
        X_train_features = self.feature_extractor.fit_transform(X_train)
        X_test_features = self.feature_extractor.transform(X_test)
        
        print(f"Feature matrix shape: {X_train_features.shape}")
        
        return X_train_features, X_test_features, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train and compare multiple models"""
        print("\n" + "="*80)
        print("TRAINING MODELS")
        print("="*80)
        
        results = train_multiple_models(X_train, X_test, y_train, y_test)
        
        # Compare models
        compare_models(results)
        
        # Plot confusion matrices
        for model_name, result in results.items():
            cm = result['metrics']['confusion_matrix']
            plot_confusion_matrix(cm, model_name.replace('_', ' ').title())
        
        # Select best model (highest F1 score)
        best_model_name = max(results.keys(), 
                             key=lambda x: results[x]['metrics']['f1_score'])
        self.model = results[best_model_name]['model']
        
        print(f"\nBest model: {best_model_name} (F1 Score: {results[best_model_name]['metrics']['f1_score']:.4f})")
        
        return results
    
    def predict(self, message):
        """
        Predict if a message is spam or ham
        
        Parameters:
        -----------
        message : str
            Input message
            
        Returns:
        --------
        str
            Prediction: 'spam' or 'ham'
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        # Preprocess
        clean_message = self.preprocessor.preprocess(message)
        
        # Extract features
        features = self.feature_extractor.transform([clean_message])
        
        # Predict
        prediction = self.model.predict(features)[0]
        
        return prediction
    
    def run_complete_pipeline(self, filepath=None):
        """Run the complete spam detection pipeline"""
        print("="*80)
        print("SPAM MAIL DETECTOR - COMPLETE PIPELINE")
        print("="*80)
        
        # Load or download data
        if filepath and os.path.exists(filepath):
            self.load_data(filepath)
        else:
            self.download_dataset()
        
        # Explore data
        self.explore_data()
        
        # Prepare features
        X_train, X_test, y_train, y_test = self.prepare_features(method='tfidf')
        
        # Train models
        results = self.train_models(X_train, X_test, y_train, y_test)
        
        # Interactive prediction
        print("\n" + "="*80)
        print("INTERACTIVE PREDICTION")
        print("="*80)
        
        test_messages = [
            "Congratulations! You've won a $1000 prize. Click here to claim now!",
            "Hey, are you free for dinner tonight?",
            "URGENT! Your account will be closed. Verify your details immediately.",
            "Can you pick up some milk on your way home?",
            "WIN FREE TICKETS! Text WIN to 12345 now!"
        ]
        
        for msg in test_messages:
            prediction = self.predict(msg)
            print(f"\nMessage: {msg}")
            print(f"Prediction: {prediction.upper()}")
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETE!")
        print("="*80)


def main():
    """Main function to run the spam detector"""
    # Create pipeline
    pipeline = SpamDetectorPipeline()
    
    # Run complete pipeline
    data_path = os.path.join('data', 'spam.csv')
    pipeline.run_complete_pipeline(filepath=data_path if os.path.exists(data_path) else None)


if __name__ == "__main__":
    main()
