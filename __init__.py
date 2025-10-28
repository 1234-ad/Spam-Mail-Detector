"""
Spam Detector Package
A complete spam detection system using machine learning
"""

__version__ = "1.0.0"
__author__ = "ML Student"

from .data_preprocessing import TextPreprocessor, preprocess_text
from .feature_extraction import FeatureExtractor
from .model_training import SpamClassifier

__all__ = [
    'TextPreprocessor',
    'preprocess_text',
    'FeatureExtractor',
    'SpamClassifier'
]
