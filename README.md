# SMS Spam Classification using NLP

A Python notebook project that explores SMS spam detection through natural language processing, feature engineering, dimensionality reduction, and machine-learning classifiers.

## NLP concepts retained

The notebook preserves the original learning workflow and concepts:

- Dataset loading, exploration, missing-value and duplicate checks
- Sentence and word tokenization
- Stop-word, punctuation, special-character, and rare-word handling
- Lancaster stemming, Porter stemming, and lemmatization
- TF-IDF and Word2Vec representations
- POS tagging with HMM, bigram, and trigram taggers
- Context-free grammar (CFG) parsing and named entity recognition (NER)
- Numerical feature engineering, VIF analysis, and chi-square feature selection
- PCA dimensionality reduction
- Logistic Regression, Softmax Regression, Gaussian Naive Bayes, Multinomial Naive Bayes, Random Forest, and SVM
- Learning curves, model comparison, classification reports, confusion matrices, and RandomizedSearchCV

## Important evaluation corrections

A single stratified 80/20 train/test split is created immediately after duplicate removal. The following data-dependent steps are fitted using training data only, then applied to the test data:

- Rare-word vocabulary rule
- TF-IDF vocabulary and IDF weights
- Numerical feature scaling
- Chi-square feature selection
- PCA components

Model comparison and Random Forest hyperparameter tuning use training data for fitting/tuning. The held-out test set is reserved for evaluation. This avoids the data leakage present in the earlier notebook workflow.

## Run the notebook

The notebook is designed for Google Colab or a local Jupyter environment.

1. Open `sms_spam_classification.ipynb` in Google Colab or Jupyter.
2. Install dependencies from `requirements.txt` (the notebook also installs Gensim in its setup cell).
3. Run cells from top to bottom.
4. The dataset is loaded from the Hugging Face dataset `daviiiidcpp1/sms-spam-combined` using the `datasets` library.
5. NLTK downloads several corpora/tagger resources during execution; an internet connection may be required the first time.

## Notes on scope

- POS taggers trained on the NLTK Treebank corpus are demonstrated on SMS messages; they are not trained on an SMS-specific POS corpus.
- NER analysis is retained as in the original workflow and is limited to the first 100 SMS messages.
- Word2Vec is retained as an exploratory embedding analysis; the supervised classifier comparison uses the TF-IDF and engineered feature matrices.
- Notebook outputs are cleared so the project can be reproduced cleanly from a fresh run.

## Repository contents

- `sms_spam_classification.ipynb` — cleaned notebook with essential corrections
- `requirements.txt` — Python dependencies
- `.gitignore` — common notebook/Python temporary files to exclude from Git
