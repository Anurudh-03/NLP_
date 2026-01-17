import streamlit as st
import nltk
import spacy
import string
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

#DOWNLOAD NLTK DATA 
nltk.download("punkt")
nltk.download("stopwords")

# LOAD SPACY MODEL
nlp = spacy.load("en_core_web_sm")

# STREAMLIT CONFIG
st.set_page_config(page_title="NLP Preprocessing", layout="wide")

# APP TITLE
st.title("NLP Preprocessing App")
st.write(
    "Tokenization, Text Cleaning, Stemming, Lemmatization, "
    "Bag of Words, TF-IDF, and Word Embeddings"
)

#USER INPUT
text = st.text_area(
    "Enter text for NLP processing",
    height=150,
    placeholder="Example: Aman is the HOD of HIT and loves NLP"
)

#  SIDEBAR OPTIONS 
option = st.sidebar.radio(
    "Select NLP Technique",
    [
        "Tokenization",
        "Text Cleaning",
        "Stemming",
        "Lemmatization",
        "Bag of Words",
        "TF-IDF",
        "Word Embeddings"
    ]
)

# PROCESS BUTTON 
if st.button("Process Text"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    # TOKENIZATION
    elif option == "Tokenization":
        st.subheader("Tokenization Output")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Sentence Tokenization")
            st.write(sent_tokenize(text))

        with col2:
            st.markdown("### Word Tokenization")
            st.write(word_tokenize(text))

        with col3:
            st.markdown("### Character Tokenization")
            st.write(list(text))

    # TEXT CLEANING 
    elif option == "Text Cleaning":
        st.subheader("Text Cleaning Output")

        text_lower = text.lower()
        cleaned_text = "".join(
            ch for ch in text_lower
            if ch not in string.punctuation and not ch.isdigit()
        )

        doc = nlp(cleaned_text)
        final_words = [t.text for t in doc if not t.is_stop]

        st.markdown("### Original Text")
        st.write(text)

        st.markdown("### Cleaned Text")
        st.write(" ".join(final_words))

    # STEMMING 
    elif option == "Stemming":
        st.subheader("Stemming Output")

        words = word_tokenize(text)
        porter = PorterStemmer()
        lancaster = LancasterStemmer()

        df = pd.DataFrame({
            "Original Word": words,
            "Porter Stemmer": [porter.stem(w) for w in words],
            "Lancaster Stemmer": [lancaster.stem(w) for w in words]
        })

        st.dataframe(df, use_container_width=True)

    #  LEMMATIZATION 
    elif option == "Lemmatization":
        st.subheader("Lemmatization using spaCy")

        doc = nlp(text)
        df = pd.DataFrame(
            [(t.text, t.pos_, t.lemma_) for t in doc],
            columns=["Word", "POS", "Lemma"]
        )

        st.dataframe(df, use_container_width=True)

    # BAG OF WORDS 
    elif option == "Bag of Words":
        st.subheader("Bag of Words Representation")

        vectorizer = CountVectorizer(
            lowercase=True,
            token_pattern=r"\b[a-zA-Z]{2,}\b"
        )

        X = vectorizer.fit_transform([text])

        df = pd.DataFrame({
            "Word": vectorizer.get_feature_names_out(),
            "Frequency": X.toarray()[0]
        }).sort_values(by="Frequency", ascending=False)

        st.dataframe(df, use_container_width=True)

        fig, ax = plt.subplots()
        ax.pie(
            df.head(10)["Frequency"],
            labels=df.head(10)["Word"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")
        st.pyplot(fig)

    #TF-IDF 
    elif option == "TF-IDF":
        st.subheader("TF-IDF Representation (Regex Based)")

        tfidf = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            token_pattern=r"\b[a-zA-Z]{2,}\b"
        )

        X = tfidf.fit_transform([text])

        df = pd.DataFrame({
            "Word": tfidf.get_feature_names_out(),
            "TF-IDF Score": X.toarray()[0]
        }).sort_values(by="TF-IDF Score", ascending=False)

        st.dataframe(df, use_container_width=True)

        fig, ax = plt.subplots()
        ax.bar(df.head(10)["Word"], df.head(10)["TF-IDF Score"])
        ax.set_xlabel("Words")
        ax.set_ylabel("TF-IDF Score")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    #  WORD EMBEDDINGS 
    elif option == "Word Embeddings":
        st.subheader("Word Embeddings (Count-based, Regex)")

        vectorizer = CountVectorizer(
            lowercase=True,
            token_pattern=r"\b[a-zA-Z]{2,}\b"
        )

        X = vectorizer.fit_transform([text])

        vocab = vectorizer.get_feature_names_out()
        embeddings = X.toarray()

        st.markdown("### Vocabulary")
        st.write(vocab.tolist())

        st.markdown("### Word Embedding Matrix")
        df = pd.DataFrame(
            embeddings,
            columns=vocab
        )
        st.dataframe(df, use_container_width=True)