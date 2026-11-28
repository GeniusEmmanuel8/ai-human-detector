import re
from pathlib import Path

import docx2txt
import pdfplumber
import streamlit as st
from joblib import load
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILES = {
    "SVM": "svm_model.pkl",
    "Decision Tree": "decision_tree_model.pkl",
    "AdaBoost": "adaboost_model.pkl",
}
LABELS = {0: "Human-written", 1: "AI-written"}


def preprocess_text(text: str) -> str:
    text = re.sub(r"\d+", "", text.lower())
    text = re.sub(r"[^\w\s]", "", text)
    ignored_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return " ".join(
        lemmatizer.lemmatize(token)
        for token in text.split()
        if len(token) > 1 and token not in ignored_words
    )


@st.cache_resource
def load_model(choice: str):
    # Each shipped pipeline already includes its own TF-IDF vectorizer.
    return load(MODEL_DIR / MODEL_FILES[choice])


def extract_text(upload) -> str:
    upload.seek(0)
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".pdf":
        with pdfplumber.open(upload) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if suffix == ".docx":
        return docx2txt.process(upload)
    if suffix == ".txt":
        return upload.read().decode("utf-8-sig")
    raise ValueError("Unsupported document type")


def main() -> None:
    st.title("AI vs Human Text Detector")
    pasted = st.text_area("Paste your text")
    upload = st.file_uploader("Or upload a PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    choice = st.selectbox("Choose a model", list(MODEL_FILES))

    if not st.button("Predict"):
        return

    if pasted.strip():
        content = pasted
    elif upload is not None:
        try:
            content = extract_text(upload)
        except Exception:
            st.error("Could not read the document. Try another file or paste the text.")
            return
    else:
        content = ""

    if not content.strip():
        st.info("Paste text or upload a document containing selectable text.")
        return

    try:
        cleaned = preprocess_text(content)
    except LookupError:
        st.error("Language data is missing. Follow the NLTK setup step in the README.")
        return

    if not cleaned:
        st.info("Try a longer sample with more words.")
        return

    try:
        model = load_model(choice)
        label = LABELS[model.predict([cleaned])[0]]
    except Exception:
        st.error("Prediction failed. Try again or select another model.")
        return

    st.subheader("Prediction")
    st.write(label)

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba([cleaned])[0]
            scores = [
                f"{LABELS[class_id]}: {score:.1%}"
                for class_id, score in zip(model.classes_, probabilities, strict=True)
            ]
        except Exception:
            st.info("Model scores are unavailable for this prediction.")
        else:
            st.caption("Model scores · " + " · ".join(scores))


if __name__ == "__main__":
    main()
