"""
Data Preprocessing Module for Spam Detection
Handles text cleaning, normalization, and preprocessing
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data
def download_nltk_resources():
    """Download necessary NLTK resources"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')


class TextPreprocessor:
    """Class to handle text preprocessing operations"""
    
    def __init__(self):
        download_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def to_lowercase(self, text):
        """Convert text to lowercase"""
        return text.lower()
    
    def remove_special_characters(self, text):
        """Remove special characters, keeping only letters and spaces"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """Tokenize text into words"""
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from token list"""
        return [word for word in tokens if word not in self.stop_words and len(word) > 2]
    
    def lemmatize(self, tokens):
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(word) for word in tokens]
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline
        
        Parameters:
        -----------
        text : str
            Input text to preprocess
            
        Returns:
        --------
        str
            Preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Step 1: Convert to lowercase
        text = self.to_lowercase(text)
        
        # Step 2: Remove special characters
        text = self.remove_special_characters(text)
        
        # Step 3: Tokenization
        tokens = self.tokenize(text)
        
        # Step 4: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Step 5: Lemmatization
        tokens = self.lemmatize(tokens)
        
        # Join tokens back to string
        return ' '.join(tokens)


def preprocess_text(text):
    """
    Convenience function for preprocessing single text
    
    Parameters:
    -----------
    text : str
        Input text to preprocess
        
    Returns:
    --------
    str
        Preprocessed text
    """
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    # Test the preprocessing
    sample_texts = [
        "WINNER!! You have won a $1000 prize! Call now: 123-456-7890",
        "Hey, are we still meeting for lunch tomorrow?",
        "Congratulations! You've been selected for a FREE vacation. Click here: http://spam.com"
    ]
    
    preprocessor = TextPreprocessor()
    
    print("Text Preprocessing Demo\n" + "="*50)
    for i, text in enumerate(sample_texts, 1):
        print(f"\nOriginal {i}: {text}")
        print(f"Cleaned {i}: {preprocessor.preprocess(text)}")
