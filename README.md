# AI vs Human Text Detector

A Streamlit app that compares three classical machine-learning classifiers on the same text. Paste a sample or upload a PDF, DOCX, or TXT document, then choose an SVM, Decision Tree, or AdaBoost classifier. Each bundled model includes its own TF-IDF vectorizer.

## Why I built it

I built this personal project to apply three classification algorithms I learned in class and compare how they behave on the same task. I used AI versus human text as the test case and built a Streamlit interface that lets me switch models without changing the input.

- **SVM** learns a decision boundary. I wanted to see how a margin-based classifier would handle sparse TF-IDF features.
- **Decision Tree** makes predictions through a sequence of feature splits. It gave me a single-tree baseline for the ensemble.
- **AdaBoost** combines weak learners and puts more weight on examples earlier learners got wrong. I wanted to see whether boosting improved on a single tree.

## What the benchmark showed

I ran the bundled models and the app's preprocessing from commit `376526d` on 1,000 English answers from the [Human ChatGPT Comparison Corpus (HC3)](https://huggingface.co/datasets/Hello-SimpleAI/HC3). With seed 42, I sampled 100 matched question pairs per domain across finance, medicine, open QA, Reddit ELI5, and computer science and AI. Each pair contributed the first human answer and the first ChatGPT answer, for 500 examples of each class.

| Classifier | Accuracy | ChatGPT answers caught | Human answers wrongly flagged |
| --- | ---: | ---: | ---: |
| SVM | **56.4%** (564/1,000) | **16.4%** (82/500) | 3.6% (18/500) |
| Decision Tree | 54.8% (548/1,000) | 15.0% (75/500) | 5.4% (27/500) |
| AdaBoost | 54.5% (545/1,000) | 11.4% (57/500) | **2.4%** (12/500) |

Always predicting human would score 50% on this balanced sample. SVM scored highest, but it still missed 418 of 500 ChatGPT answers. AdaBoost wrongly flagged the fewest human answers while missing the most ChatGPT answers. Looking at both error rates showed how much the overall accuracy concealed.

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

The original training data is unavailable, so overlap with HC3 could not be ruled out. The results describe this sample of English question-answer text and do not establish performance on essays, other domains, or newer generators. The observed miss rates make the app unsuitable for deciding who wrote a document. PDFs need selectable text, and TXT files need UTF-8 encoding.
