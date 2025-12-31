# SMS Spam Classifier

A machine learning project that classifies SMS messages as spam or ham using SVM with **98.7% accuracy**.

## Results

| Metric | Spam | Ham |
|--------|------|-----|
| Precision | 0.99 | 0.99 |
| Recall | 0.92 | 1.00 |
| F1-Score | 0.96 | 0.99 |

**Overall Accuracy: 98.74%**

## Installation

```bash
pip install pandas numpy scikit-learn joblib matplotlib
```

## Usage

```python
import joblib

# Load model
pipeline = joblib.load('spam_detector.pkl')

# Predict
messages = ["Win free cash now!", "Hey, how are you?"]
predictions = pipeline.predict(messages)
print(predictions)  # ['spam', 'ham']
```

## Project Structure

```
├── Untitled4.ipynb       # Main notebook
├── spam.csv              # Dataset (5,572 messages)
├── spam_detector.pkl     # Trained model
└── README.md
```

## Technical Details

- **Model**: SVM with linear kernel
- **Features**: TF-IDF vectorization (1000 max features)
- **Preprocessing**: Lowercase, remove special characters
- **Dataset**: SMS Spam Collection from UCI ML Repository

## Training

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

pipeline = Pipeline([
    ('vectorizer', TfidfVectorizer(max_features=1000)),
    ('classifier', SVC(kernel='linear'))
])

pipeline.fit(X_train, y_train)
joblib.dump(pipeline, 'spam_detector.pkl')
```

## License

MIT License# SMS Spam Classifier

A machine learning project that classifies SMS messages as spam or ham (legitimate) using Support Vector Machine (SVM) with TF-IDF vectorization.

## 📊 Project Overview

This project implements a text classification system to identify spam messages with **98.7% accuracy**. The classifier uses natural language processing techniques and supervised learning to distinguish between spam and legitimate messages.

## 🎯 Results

### Model Performance

| Metric | Ham | Spam | Overall |
|--------|-----|------|---------|
| **Precision** | 0.99 | 0.99 | 0.99 |
| **Recall** | 1.00 | 0.92 | 0.99 |
| **F1-Score** | 0.99 | 0.96 | 0.99 |
| **Accuracy** | - | - | **98.74%** |

### Cross-Validation Scores
```
[0.9849, 0.9871, 0.9860, 0.9860, 0.9892, 0.9828]
Mean CV Score: 98.6%
```

### Key Insights
- ✅ **No false positives** - Zero legitimate messages marked as spam
- ✅ **High precision** - 99% of spam predictions are correct
- ⚠️ **7% spam leakage** - ~13 out of 168 spam messages got through
- 🎯 **Production-ready** - Performance exceeds many commercial filters

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
```

### Installation

1. Clone the repository
```bash
git clone https://github.com/yourusername/spam-classifier.git
cd spam-classifier
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the notebook
```bash
jupyter notebook Untitled4.ipynb
```

## 📁 Project Structure

```
spam-classifier/
│
├── Untitled4.ipynb          # Main notebook with full analysis
├── spam.csv                 # SMS spam collection dataset
├── spam_detector.pkl        # Trained model (pipeline)
├── requirements.txt         # Project dependencies
└── README.md               # This file
```

## 🔧 Technical Details

### Data Preprocessing
- **Lowercasing** - Convert all text to lowercase
- **Cleaning** - Remove special characters and numbers
- **Text length analysis** - Message length distribution

### Feature Engineering
- **TF-IDF Vectorization** - Extract top 1000 features
- **Text representation** - Convert text to numerical vectors

### Model
- **Algorithm**: Support Vector Machine (SVM)
- **Kernel**: Linear
- **Vectorization**: TF-IDF with 1000 max features
- **Pipeline**: Integrated preprocessing and classification

### Training Details
- **Dataset size**: 5,572 messages
- **Train-test split**: 80-20
- **Cross-validation**: 6-fold CV
- **Class distribution**: 
  - Ham: ~87%
  - Spam: ~13%

## 💻 Usage

### Load and Predict

```python
import joblib

# Load the trained model
pipeline = joblib.load('spam_detector.pkl')

# Predict on new messages
messages = [
    "Congratulations! You won $1000",
    "Hey, are we meeting tomorrow?"
]

predictions = pipeline.predict(messages)
print(predictions)  # ['spam', 'ham']
```

### Training from Scratch

```python
import pandas as pd
import re
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

# Load data
df = pd.read_csv('spam.csv', encoding='latin-1')

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return text.strip()

df['clean'] = df['v2'].apply(clean_text)

# Create and train pipeline
pipeline = Pipeline([
    ('vectorizer', TfidfVectorizer(max_features=1000)),
    ('classifier', SVC(kernel='linear'))
])

pipeline.fit(df['clean'], df['v1'])

# Save model
joblib.dump(pipeline, 'spam_detector.pkl')
```

## 📊 Data

**Dataset**: SMS Spam Collection
- **Source**: UCI Machine Learning Repository
- **Size**: 5,572 messages
- **Format**: CSV with label and message columns
- **Encoding**: latin-1

### Sample Data

| Label | Message |
|-------|---------|
| ham | "Go until jurong point, crazy.. Available only..." |
| ham | "Ok lar... Joking wif u oni..." |
| spam | "Free entry in 2 a wkly comp to win FA Cup final..." |

## 🛠️ Dependencies

```txt
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
matplotlib>=3.7.0
jupyter>=1.0.0
```

## 📈 Future Improvements

- [ ] Add LSTM/BERT models for comparison
- [ ] Implement ensemble methods
- [ ] Feature engineering (message length, capital ratio)
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Deploy as REST API
- [ ] Add real-time prediction interface

## 🔍 Confusion Matrix Analysis

```
              Ham    Spam
Actual Ham    947     0     ← Perfect classification
Actual Spam    13   155    ← 13 spam missed
```

**Interpretation:**
- **True Negatives (947)**: Correctly identified legitimate messages
- **False Positives (0)**: No legitimate messages marked as spam ✅
- **False Negatives (13)**: Spam that got through (~7.7%)
- **True Positives (155)**: Correctly identified spam

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Created as a one-night machine learning project to build a production-ready spam classifier.

## 🙏 Acknowledgments

- SMS Spam Collection Dataset from UCI ML Repository
- scikit-learn library for ML tools
- pandas for data manipulation

---

**Note**: This model was trained on SMS data and works best for short text messages. For email spam detection, additional features and retraining would be recommended.