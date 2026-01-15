import streamlit as st
import joblib
import re
import spacy
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def load_all_resources():
    nlp = spacy.load('en_core_web_sm', disable=['ner', 'parser'])
    model = joblib.load('spam_classifier.pkl') 
    vectorizer = joblib.load('vectorizer.pkl')
    
    return nlp, model, vectorizer

nlp, model, vectorizer = load_all_resources()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def preprocessing_pipeline(text):
    text = clean_text(text)
    doc = nlp(text)
    lemmas = [token.lemma_ for token in doc if not token.is_stop]
    return " ".join(lemmas)

st.set_page_config(page_title="Detektor Spam/Ham", layout="wide")

page = st.sidebar.radio("Wybierz:", 
    ["Strona główna", "Klasyfikator", "Analiza modelu"])

if page == "Strona główna":
    st.title("Projekt: Klasyfikator spamu z wykorzystaniem NLP")
    st.markdown("""
    ### O projekcie
    Celem projektu jest stworzenie aplikacji webowej do automatycznego wykrywania wiadomości
    spamowych z wykorzystaniem technik przetwarzania języka naturalnego (NLP) i uczenia maszynowego.
    Projekt obejmuje pełny proces: od przygotowania danych, przez budowę i trening
    modelu, aż po wdrożenie w postaci interaktywnej aplikacji.
    
    ### Informacje o zbiorze danych
    Wykorzystano zbiór danych (5625 unikalnych próbek teksty) zawierający wiadomości tekstowe oznaczone etykietami:
    * **HAM**: Wiadomości pożądane.
    * **SPAM**: Wiadomości niepożądane - phising, reklamy.
    
    Ok. 67% wszystkich próbek stanowią wiadomośći typu HAM, a 33% SPAM.
    
    ### Opis użytych technik 
    * **Preprocessing**: Oczyszczanie tekstu z cyfr i znaków, lematyzacja słów za pomocą SpaCy, usunięcie stop words.
    * **Wektoryzacja**: TF-IDF (Term Frequency-Inverse Document Frequency).
    * **Model**: Random Forest.
    """)

elif page == "Klasyfikator":
    st.title("Klasyfikator SPAM/HAM")

    st.subheader("Gotowe przykładowe teksty")
    examples = {
        "Wybierz przykład": "",
        "SPAM: Wygrana": "CONGRATULATIONS! You have won a 1000$ Walmart gift card. Click here to claim your prize now!",
        "SPAM: Alert bezpieczeństwa": "Urgent: Your account has been compromised. Please login at secure-bank.com to verify your identity.",
        "HAM: Spotkanie": "Hey, are we still meeting for coffee at 5 PM? Let me know.",
        "HAM: Notatki": "Can you send me the notes from today's lecture? I couldn't make it."
    }
    
    selected_example = st.selectbox("Możesz wybrać gotowy przykład, aby przetestować model:", list(examples.keys()))
    
    input_text = examples[selected_example] if selected_example != "Wybierz przykład..." else ""
    user_input = st.text_area("Wpisz treść wiadomości lub skorzystaj z przykładu powyżej:", value=input_text, height=150)
    
    if st.button("Klasyfikuj"):
        if user_input:
            processed_text = preprocessing_pipeline(user_input) 
            vec_text = vectorizer.transform([processed_text])
            
            prediction = model.predict(vec_text)[0]
            probs = model.predict_proba(vec_text)[0]
            classes = model.classes_

            st.divider()
            color = "red" if prediction == "SPAM" else "green"
            st.markdown(f"## Wynik: :{color}[{prediction}]")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("### Pewność modelu:")
                prob_df = pd.DataFrame({'Klasa': classes, 'Prawdopodobieństwo': probs})
                prob_df['Prawdopodobieństwo'] = prob_df['Prawdopodobieństwo'].map("{:.2%}".format)
                st.table(prob_df)

            with col2:
                fig, ax = plt.subplots(figsize=(5, 3))
                sns.barplot(x='Klasa', y='Prawdopodobieństwo', data=pd.DataFrame({'Klasa': classes, 'Prawdopodobieństwo': probs}), 
                            palette={'HAM': 'green', 'SPAM': 'red'}, ax=ax)
                ax.set_ylim(0, 1)
                st.pyplot(fig)
                
            st.info(f"**Co widzi model po preprocessingu:** `{processed_text}`")
        else:
            st.warning("Wprowadź tekst wiadomości.")
elif page == "Analiza modelu":
    st.title("Analiza i Porównanie Modeli")

    st.header("1. Metryki najlepszego modelu (Random Forest)")
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Accuracy", "99%") 
    col2.metric("Precision (SPAM)", "99%")
    col3.metric("Recall (SPAM)", "97%")
    col4.metric("F1-Score", "98%")

    st.divider()

    st.header("2. Porównanie różnych modeli")
    st.write("W trakcie prac nad projektem przetestowano kilka algorytmów klasyfikacji. Poniżej zestawienie wyników:")

    comparison_data = pd.DataFrame({
        'Model': [
            'Random Forest', 
            'Logistic Regression', 
            'Naive Bayes (Optimized)', 
            'Naive Bayes (Default)'
        ],
        'Accuracy': [0.9884, 0.9813, 0.9804, 0.9796],
        'Precision': [0.9885, 0.9940, 0.9911, 0.9911],
        'Recall': [0.9745, 0.9462, 0.9462, 0.9433],
        'F1-Score': [0.9815, 0.9695, 0.9681, 0.9666]
    })

    st.dataframe(comparison_data, use_container_width=True)

    st.subheader("Wizualizacja skuteczności (Accuracy)")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x='Accuracy', y='Model', data=comparison_data, palette='magma', ax=ax)
    ax.set_xlim(0.8, 1.0) 
    for i in ax.containers:
        ax.bar_label(i, fmt='%.3f', padding=3)
    
    st.pyplot(fig)

    st.divider()
    st.header("3. Macierz pomyłek (Confusion Matrix)")
    st.image('macierz_pomylek.png', caption='Porównanie Macierzy Pomyłek')

    st.write("""
    **Wnioski z porównania:**
    Jak widać na powyższych wykresach, model **Random Forest** lepiej radzi sobie z klasyfikacją wiadomości typu HAM (ma mniej fałszywych alarmów). 
    Model Logistic Regression, mimo że szybki, częściej mylił się w przypadku... [tu wpisz co zauważyłeś]. 
    Dlatego to właśnie Random Forest został zaimplementowany w głównym klasyfikatorze aplikacji.
    """)
