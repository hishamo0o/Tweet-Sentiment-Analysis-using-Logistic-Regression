# Tweet Sentiment Analysis using Logistic Regression

A lightweight Python project that implements a sentiment analysis pipeline on a Twitter dataset from NLTK. The model extracts frequency-based features from preprocessed text and classifies tweets into **Positive** or **Negative** sentiment using a Logistic Regression classifier.

---

## 🚀 Features & Methodology

The project implements a complete Natural Language Processing (NLP) pipeline, consisting of the following key stages:

1. **Text Preprocessing**:
   * **Tokenization**: Uses NLTK's specialized `TweetTokenizer` to properly handle handles, hashtags, and punctuation.
   * **Stop Words Removal**: Filters out common English stop words that do not contribute to sentiment.
   * **Stemming**: Applies the `PorterStemmer` to reduce words to their base or root form.

2. **Feature Extraction**:
   * Builds a dynamic frequency dictionary mapping each word-sentiment pair to its occurrence count.
   * Transforms each tweet into a compact **2-dimensional feature vector**: `[positive_frequency_sum, negative_frequency_sum]`.

3. **Model Training**:
   * Bundles the preprocessing and feature engineering steps alongside a **Logistic Regression** classifier into a clean, reusable Scikit-Learn `Pipeline`.

---

## 📊 Evaluation Results

The model achieved exceptionally high metrics on the validation subset:

### Classification Report

```text
              precision    recall  f1-score   support

    Negative       1.00      0.99      1.00       513
    Positive       0.99      1.00      0.99       487

    accuracy                           0.99      1000
   macro avg       0.99      1.00      0.99      1000
weighted avg       1.00      0.99      1.00      1000

---

## ⚠️ Important Note on Performance & Dataset Complexity

While the model achieves an Overall Validation Accuracy of 99.50%, it is crucial to interpret this result with caution:

* **Dataset Simplicity:** The NLTK Twitter dataset is highly curated, well-balanced, and relatively simple. The vocabulary used to express positive and negative sentiments is distinct and repetitive.
* **Real-World Deviation:** This near-perfect accuracy **does not match real-world performance**. In production environments, live Twitter/X data contains severe class imbalances, heavy sarcasm, complex slang, evolving internet memes, multi-word negation, and highly ambiguous contexts that a simple frequency-based linear model cannot easily capture.

> 💡 **Conclusion:** This project serves as an excellent baseline and a proof-of-concept for manual NLP feature engineering rather than a production-ready sentiment engine.

---

## 🛠️ Prerequisites & Installation

To run this notebook locally, ensure you have Python installed along with the required dependencies:

```bash
pip install nltk scikit-learn numpy
You will also need to download the necessary NLTK data bundles inside your script or notebook:

```python
import nltk
nltk.download('twitter_samples')
nltk.download('stopwords')

---

## 📖 Usage

1. **Clone this repository:**
```bash
   git clone [https://github.com/yourusername/tweet-sentiment-logistic-regression.git](https://github.com/yourusername/tweet-sentiment-logistic-regression.git)

2. **Open the Jupyter Notebook:**
```bash
   jupyter notebook sentiment_analysis.ipynb

3. **Run the pipeline:**
	Run all celss to see the data preprocessing, feature engineering matrices , and pipeline evaluation steps.