"""
Simple Demo Script
Test the spam detector with a few examples
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import preprocess_text
from feature_extraction import FeatureExtractor

def demo_preprocessing():
    """Demonstrate text preprocessing"""
    print("="*80)
    print("SPAM DETECTOR - QUICK DEMO")
    print("="*80)
    
    print("\n1. TEXT PREPROCESSING DEMO")
    print("-"*80)
    
    sample_messages = [
        "WINNER!! You have won a $1000 cash prize! Call 123-456-7890 NOW!!!",
        "Hey mom, I'll be home late tonight. Don't wait up for me.",
        "URGENT: Your bank account has been compromised. Click http://fake-bank.com to verify",
        "Can you pick up some groceries on your way home? Thanks!",
        "FREE! FREE! FREE! Click here for amazing offers: www.spam.com"
    ]
    
    for i, msg in enumerate(sample_messages, 1):
        print(f"\nMessage {i}:")
        print(f"Original: {msg}")
        print(f"Cleaned:  {preprocess_text(msg)}")
    
    print("\n" + "="*80)

def demo_feature_extraction():
    """Demonstrate feature extraction"""
    print("\n2. FEATURE EXTRACTION DEMO")
    print("-"*80)
    
    # Sample preprocessed texts
    texts = [
        "free prize winner congratulations click",
        "meeting lunch tomorrow friend",
        "urgent account verify click link",
        "dinner tonight sounds great",
        "offer discount buy click"
    ]
    
    print("\nSample texts:")
    for i, text in enumerate(texts, 1):
        print(f"{i}. {text}")
    
    # TF-IDF
    print("\n\nExtracting TF-IDF features...")
    extractor = FeatureExtractor(method='tfidf', max_features=20)
    features = extractor.fit_transform(texts)
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Feature names (sample): {list(extractor.get_feature_names()[:10])}")
    
    print("\n" + "="*80)

def demo_info():
    """Display project information"""
    print("\n3. PROJECT INFORMATION")
    print("-"*80)
    
    info = """
This is a complete Spam Mail Detector project that includes:

✓ Text Preprocessing (lowercasing, stopword removal, lemmatization)
✓ Feature Extraction (Bag of Words, TF-IDF)
✓ Multiple ML Models (Naive Bayes, Logistic Regression, SVM, Random Forest)
✓ Performance Evaluation (Accuracy, Precision, Recall, F1-Score)
✓ Visualizations (confusion matrices, word clouds, comparisons)

FILES CREATED:
- src/data_preprocessing.py    - Text preprocessing module
- src/feature_extraction.py    - Feature extraction module
- src/model_training.py        - Model training and evaluation
- src/spam_detector.py         - Complete pipeline (MAIN FILE)
- notebooks/spam_detector.ipynb - Interactive Jupyter notebook
- requirements.txt             - Required packages
- README.md                    - Full documentation
- QUICKSTART.md               - Quick start guide

NEXT STEPS:
1. Install dependencies: pip install -r requirements.txt
2. Run the complete pipeline: python src/spam_detector.py
   OR
3. Open Jupyter notebook: jupyter notebook
   Then open: notebooks/spam_detector.ipynb

EXPECTED PERFORMANCE:
- Naive Bayes: ~97-98% accuracy
- Logistic Regression: ~95-97% accuracy
- SVM: ~97-98% accuracy
- Random Forest: ~96-97% accuracy

The dataset will be downloaded automatically when you run the main script!
    """
    
    print(info)
    print("="*80)

if __name__ == "__main__":
    try:
        demo_preprocessing()
        demo_feature_extraction()
        demo_info()
        
        print("\n✅ Demo completed successfully!")
        print("\nReady to run the full project? Execute:")
        print("  python src/spam_detector.py")
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        print("\nMake sure to install requirements first:")
        print("  pip install -r requirements.txt")
