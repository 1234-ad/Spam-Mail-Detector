"""
Feature Extraction Module for Spam Detection
Implements Bag of Words and TF-IDF vectorization
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd


class FeatureExtractor:
    """Class to handle feature extraction from text"""
    
    def __init__(self, method='tfidf', max_features=3000, ngram_range=(1, 2)):
        """
        Initialize feature extractor
        
        Parameters:
        -----------
        method : str
            'bow' for Bag of Words or 'tfidf' for TF-IDF
        max_features : int
            Maximum number of features to extract
        ngram_range : tuple
            The lower and upper boundary of n-grams
        """
        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        
        if method == 'bow':
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                lowercase=True,
                stop_words=None  # Already removed in preprocessing
            )
        elif method == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                lowercase=True,
                stop_words=None  # Already removed in preprocessing
            )
        else:
            raise ValueError("method must be 'bow' or 'tfidf'")
    
    def fit_transform(self, texts):
        """
        Fit vectorizer and transform texts to features
        
        Parameters:
        -----------
        texts : array-like
            List of text documents
            
        Returns:
        --------
        array
            Feature matrix
        """
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        """
        Transform texts to features using fitted vectorizer
        
        Parameters:
        -----------
        texts : array-like
            List of text documents
            
        Returns:
        --------
        array
            Feature matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted yet. Call fit_transform first.")
        return self.vectorizer.transform(texts)
    
    def get_feature_names(self):
        """Get feature names"""
        return self.vectorizer.get_feature_names_out()
    
    def get_top_features(self, n=20):
        """
        Get top n features by frequency/importance
        
        Parameters:
        -----------
        n : int
            Number of top features to return
            
        Returns:
        --------
        list
            Top n feature names
        """
        feature_names = self.get_feature_names()
        return feature_names[:n] if len(feature_names) >= n else feature_names


def extract_features_bow(X_train, X_test, max_features=3000, ngram_range=(1, 2)):
    """
    Extract Bag of Words features
    
    Parameters:
    -----------
    X_train : array-like
        Training texts
    X_test : array-like
        Test texts
    max_features : int
        Maximum number of features
    ngram_range : tuple
        N-gram range
        
    Returns:
    --------
    tuple
        (X_train_features, X_test_features, vectorizer)
    """
    extractor = FeatureExtractor(method='bow', max_features=max_features, ngram_range=ngram_range)
    X_train_features = extractor.fit_transform(X_train)
    X_test_features = extractor.transform(X_test)
    return X_train_features, X_test_features, extractor


def extract_features_tfidf(X_train, X_test, max_features=3000, ngram_range=(1, 2)):
    """
    Extract TF-IDF features
    
    Parameters:
    -----------
    X_train : array-like
        Training texts
    X_test : array-like
        Test texts
    max_features : int
        Maximum number of features
    ngram_range : tuple
        N-gram range
        
    Returns:
    --------
    tuple
        (X_train_features, X_test_features, vectorizer)
    """
    extractor = FeatureExtractor(method='tfidf', max_features=max_features, ngram_range=ngram_range)
    X_train_features = extractor.fit_transform(X_train)
    X_test_features = extractor.transform(X_test)
    return X_train_features, X_test_features, extractor


if __name__ == "__main__":
    # Test feature extraction
    sample_texts = [
        "free prize winner congratulations",
        "meeting lunch tomorrow friend",
        "click link free offer win prize",
        "dinner tonight sounds great"
    ]
    
    print("Feature Extraction Demo\n" + "="*50)
    
    # Bag of Words
    print("\nBag of Words:")
    bow_extractor = FeatureExtractor(method='bow', max_features=20)
    bow_features = bow_extractor.fit_transform(sample_texts)
    print(f"Feature matrix shape: {bow_features.shape}")
    print(f"Feature names: {bow_extractor.get_feature_names()[:10]}")
    
    # TF-IDF
    print("\nTF-IDF:")
    tfidf_extractor = FeatureExtractor(method='tfidf', max_features=20)
    tfidf_features = tfidf_extractor.fit_transform(sample_texts)
    print(f"Feature matrix shape: {tfidf_features.shape}")
    print(f"Feature names: {tfidf_extractor.get_feature_names()[:10]}")
