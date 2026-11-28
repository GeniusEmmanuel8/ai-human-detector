# AI vs Human Text Detector

A Streamlit app that compares three classical machine-learning classifiers on the same text. Paste a sample or upload a PDF, DOCX, or TXT document, then choose an SVM, Decision Tree, or AdaBoost classifier. Each bundled model includes its own TF-IDF vectorizer.

Emmanuel Ojo built the app to connect document extraction and text preprocessing to the three trained classifiers.

## Run locally

Tested with Python 3.12. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Paste “I walked across campus yesterday and finished my homework at the library.” Select a model and click **Predict**. The app displays an AI-written or human-written label. Some classifiers also return model scores.

If the NLTK download fails, get `stopwords.zip` and `wordnet.zip` from the [official NLTK data repository](https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora) and put both files in `~/nltk_data/corpora/`.

## Project files

- `app.py` handles the interface, document extraction, preprocessing, and inference.
- `models/` contains the three trained pipelines and a standalone vectorizer retained as a historical artifact. The app only loads the selected pipeline.
- `requirements.txt` lists the tested direct dependencies. The scikit-learn pin matches the bundled models.
- `tests/test_app.py` exercises predictions and invalid-input recovery. Run it with `python -m unittest discover -s tests -v` after installing the NLTK corpora.

## Limits

The labels are model predictions and can be wrong. The repository ships inference artifacts without a reproducible training dataset or held-out evaluation, so it provides no verified accuracy estimate. Model scores should not be treated as proof of authorship. PDFs need selectable text, and TXT files need UTF-8 encoding.
