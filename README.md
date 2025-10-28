# Spam Mail Detector

A machine learning project that classifies emails/SMS messages as spam or ham (non-spam) using Natural Language Processing techniques.

## Project Overview

This project demonstrates:
- Text preprocessing and cleaning
- Feature extraction (Bag of Words and TF-IDF)
- Binary classification using multiple algorithms
- Model evaluation and comparison

## Dataset

The project uses the SMS Spam Collection Dataset from UCI Machine Learning Repository.

## Project Structure

```
Spam Mail Detector/
│
├── data/
│   └── spam.csv               # Dataset (will be downloaded)
│
├── notebooks/
│   └── spam_detector.ipynb    # Jupyter notebook with full analysis
│
├── src/
│   ├── data_preprocessing.py  # Text preprocessing functions
│   ├── feature_extraction.py  # Feature engineering
│   ├── model_training.py      # Model training and evaluation
│   └── spam_detector.py       # Main application
│
├── requirements.txt           # Project dependencies
└── README.md                  # This file
```

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Download the dataset (or the script will download it automatically):
   - The SMS Spam Collection dataset will be automatically downloaded from UCI repository

## Usage

### Run the complete pipeline:
```bash
python src/spam_detector.py
```

### Use individual modules:
```python
from src.data_preprocessing import preprocess_text
from src.model_training import train_and_evaluate

# Preprocess your text
clean_text = preprocess_text("Your message here")

# Train models
results = train_and_evaluate(X_train, X_test, y_train, y_test)
```

## Features

1. **Text Preprocessing**:
   - Lowercasing
   - Removal of special characters and numbers
   - Stopword removal
   - Tokenization
   - Lemmatization

2. **Feature Extraction**:
   - Bag of Words (CountVectorizer)
   - TF-IDF (Term Frequency-Inverse Document Frequency)

3. **Models Implemented**:
   - Naive Bayes (MultinomialNB)
   - Logistic Regression
   - Support Vector Machine (SVM)
   - Random Forest

4. **Evaluation Metrics**:
   - Accuracy
   - Precision
   - Recall
   - F1 Score
   - Confusion Matrix

## Results

The models achieve the following performance (approximate):
- Naive Bayes: ~96-98% accuracy
- Logistic Regression: ~95-97% accuracy
- SVM: ~97-98% accuracy

## Skills Demonstrated

- Text preprocessing and cleaning
- Feature extraction from text data
- Binary classification
- Model evaluation and comparison
- Basic NLP techniques
- Python programming
- scikit-learn library usage

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- nltk
- matplotlib
- seaborn

## License

This project is for educational purposes.

## Author

Machine Learning Student

## Acknowledgments

- UCI Machine Learning Repository for the SMS Spam Collection Dataset
- scikit-learn documentation
- NLTK library
