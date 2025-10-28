# Spam Mail Detector - Quick Start Guide

## Installation

1. **Install Python** (if not already installed)
   - Download from: https://www.python.org/downloads/
   - Version 3.7 or higher required

2. **Open Terminal/Command Prompt** in the project directory

3. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Project

### Option 1: Run the Complete Pipeline (Recommended)

```bash
cd src
python spam_detector.py
```

This will:
- Download the dataset automatically
- Perform exploratory data analysis
- Preprocess the text data
- Extract features using TF-IDF
- Train multiple models (Naive Bayes, Logistic Regression, SVM, Random Forest)
- Compare model performance
- Test with sample messages

### Option 2: Use Jupyter Notebook (Interactive)

```bash
jupyter notebook
```

Then open: `notebooks/spam_detector.ipynb`

This provides an interactive environment to:
- Step through each part of the analysis
- Visualize results
- Experiment with different parameters

### Option 3: Use Individual Modules

```python
from src.data_preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor
from src.model_training import SpamClassifier

# Preprocess text
preprocessor = TextPreprocessor()
clean_text = preprocessor.preprocess("Your message here")

# Extract features
extractor = FeatureExtractor(method='tfidf')
# ... (see documentation)

# Train model
classifier = SpamClassifier(model_type='naive_bayes')
# ... (see documentation)
```

## Expected Output

The program will display:
1. Dataset statistics and visualizations
2. Preprocessing examples
3. Feature extraction details
4. Training progress for each model
5. Performance metrics (Accuracy, Precision, Recall, F1-Score)
6. Confusion matrices
7. Model comparison charts
8. Predictions on sample messages

## Typical Results

- **Naive Bayes**: ~97-98% accuracy
- **Logistic Regression**: ~95-97% accuracy
- **SVM**: ~97-98% accuracy
- **Random Forest**: ~96-97% accuracy

## Troubleshooting

### Issue: "No module named 'nltk'"
**Solution**: Run `pip install nltk`

### Issue: NLTK data not found
**Solution**: The script downloads it automatically, but you can manually run:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Issue: Dataset download fails
**Solution**: Manually download from:
https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection

Extract and place `SMSSpamCollection` file in the `data/` folder.

## Project Structure

```
Spam Mail Detector/
│
├── data/                          # Dataset folder
│   └── spam.csv                   # SMS Spam Collection dataset
│
├── notebooks/
│   └── spam_detector.ipynb        # Interactive Jupyter notebook
│
├── src/
│   ├── data_preprocessing.py      # Text preprocessing
│   ├── feature_extraction.py      # Feature engineering
│   ├── model_training.py          # Model training & evaluation
│   └── spam_detector.py           # Main application
│
├── requirements.txt               # Dependencies
├── README.md                      # Full documentation
└── QUICKSTART.md                  # This file
```

## Next Steps

1. **Experiment**: Try different parameters in the notebook
2. **Deploy**: Create a simple web interface using Flask/Streamlit
3. **Improve**: Try deep learning models or handle class imbalance
4. **Learn**: Review the code to understand each component

## Need Help?

- Check the full README.md for detailed documentation
- Review the code comments in each module
- Experiment with the Jupyter notebook for interactive learning

## Key Learning Outcomes

After completing this project, you will have learned:
- ✅ Text preprocessing techniques
- ✅ Feature extraction (Bag of Words, TF-IDF)
- ✅ Binary classification with multiple algorithms
- ✅ Model evaluation and comparison
- ✅ Basic NLP concepts
- ✅ Python and scikit-learn usage

Happy Learning! 🚀
