import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Analisis Sentimen BPJS", layout="wide")

st.title("📊 Analisis Sentimen Aplikasi BPJS")
st.write("Perbandingan Metode Lexicon Based dan Rating Based menggunakan SVM")

# ==========================
# LOAD DATA
# ==========================
@st.cache_data
def load_data():
    return pd.read_csv("hasil_sentimen_ulasan_app_bpjs.csv")

df = load_data()

# ==========================
# FUNCTION TRAINING
# ==========================
def train_model(label_column):

    X = df['stemming']
    y = df[label_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train.fillna(''))
    X_test_vec = vectorizer.transform(X_test.fillna(''))

    model = SVC(kernel='linear')
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    return acc, y_test, y_pred, model, vectorizer


# ==========================
# MENU
# ==========================
menu = st.sidebar.radio(
    "Menu Navigasi",
    ["Overview", "Lexicon Based", "Rating Based", "Perbandingan"]
)

# =====================================================
# OVERVIEW
# =====================================================
if menu == "Overview":

    st.header("📂 Overview Dataset")
    st.write("Jumlah Data:", len(df))
    st.dataframe(df.head())

    st.subheader("Distribusi Sentimen")
    sentiment_counts = df['sentiment_label'].value_counts()

    fig, ax = plt.subplots()
    sns.barplot(x=sentiment_counts.index,
                y=sentiment_counts.values,
                ax=ax)
    st.pyplot(fig)

# =====================================================
# LEXICON
# =====================================================
elif menu == "Lexicon Based":

    st.header("🔎 Lexicon Based (SVM Training)")

    if st.button("🚀 Train Model Lexicon"):

        with st.spinner("Training model Lexicon..."):

            acc, y_test, y_pred, model, vectorizer = train_model("sentiment_label")

            st.success(f"Akurasi Lexicon: {acc*100:.2f}%")

            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d',
                        xticklabels=model.classes_,
                        yticklabels=model.classes_,
                        cmap="Blues",
                        ax=ax)
            st.pyplot(fig)

            st.subheader("Classification Report")
            st.text(classification_report(y_test, y_pred))

            pickle.dump(model, open("model_lexicon.pkl", "wb"))
            pickle.dump(vectorizer, open("vectorizer_lexicon.pkl", "wb"))

            st.success("Model Lexicon berhasil disimpan!")

# =====================================================
# RATING
# =====================================================
elif menu == "Rating Based":

    st.header("⭐ Rating Based (SVM Training)")

    if st.button("🚀 Train Model Rating"):

        with st.spinner("Training model Rating..."):

            acc, y_test, y_pred, model, vectorizer = train_model("rating_label")

            st.success(f"Akurasi Rating: {acc*100:.2f}%")

            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d',
                        xticklabels=model.classes_,
                        yticklabels=model.classes_,
                        cmap="Greens",
                        ax=ax)
            st.pyplot(fig)

            st.subheader("Classification Report")
            st.text(classification_report(y_test, y_pred))

            pickle.dump(model, open("model_rating.pkl", "wb"))
            pickle.dump(vectorizer, open("vectorizer_rating.pkl", "wb"))

            st.success("Model Rating berhasil disimpan!")

# =====================================================
# PERBANDINGAN
# =====================================================
elif menu == "Perbandingan":

    st.header("📈 Perbandingan Akurasi")

    if st.button("Bandingkan Sekarang"):

        with st.spinner("Melatih kedua model..."):

            acc_lex, _, _, _, _ = train_model("sentiment_label")
            acc_rat, _, _, _, _ = train_model("rating_label")

            col1, col2 = st.columns(2)

            col1.metric("Akurasi Lexicon", f"{acc_lex*100:.2f}%")
            col2.metric("Akurasi Rating", f"{acc_rat*100:.2f}%")

            fig, ax = plt.subplots()
            sns.barplot(
                x=["Lexicon", "Rating"],
                y=[acc_lex*100, acc_rat*100],
                ax=ax
            )
            plt.ylabel("Accuracy (%)")
            st.pyplot(fig)

            if acc_lex > acc_rat:
                st.success("Metode terbaik: Lexicon Based")
            else:
                st.success("Metode terbaik: Rating Based")
