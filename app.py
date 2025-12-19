import os
import json
import random
import pickle
import base64
import numpy as np
import nltk
import streamlit as st
import streamlit.components.v1 as components

from pathlib import Path
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from gtts import gTTS
from googletrans import Translator

# ---------------- BASIC SETUP ----------------
st.set_page_config(page_title="Healthcare Chatbot", layout="centered")
lemmatizer = WordNetLemmatizer()
translator = Translator()
nltk.download("punkt")

# ---------------- LANGUAGE DETECTION ----------------
def detect_language_safe(text):
    for ch in text:
        if '\u0B80' <= ch <= '\u0BFF':  # Tamil Unicode
            return "ta"
    return "en"

# ---------------- LOAD FILES ----------------
with open("intents.json", encoding="utf-8") as f:
    intents = json.load(f)

words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))

MODEL_PATH = "chatbot_model.h5"
if not Path(MODEL_PATH).exists():
    import train_chatbot  # train once if missing

model = load_model(MODEL_PATH, compile=False)

# ---------------- NLP FUNCTIONS ----------------
def clean_sentence(sentence):
    return [
        lemmatizer.lemmatize(w.lower())
        for w in nltk.word_tokenize(sentence)
    ]

def bag_of_words(sentence):
    sentence_words = clean_sentence(sentence)
    bag = [1 if w in sentence_words else 0 for w in words]
    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    result = model.predict(np.array([bow]), verbose=0)[0]
    ERROR_THRESHOLD = 0.25
    results = [(i, r) for i, r in enumerate(result) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return classes[results[0][0]] if results else None

def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I could not understand."

# ---------------- EMERGENCY CHECK ----------------
def emergency_check(text):
    emergency_words = [
        "chest pain", "heart attack", "difficulty breathing",
        "severe bleeding", "stroke", "unconscious"
    ]
    return any(w in text.lower() for w in emergency_words)

# ---------------- AUTO PLAY AUDIO ----------------
def speak_autoplay(text, lang):
    tts = gTTS(text=text, lang=lang)
    filename = "reply.mp3"
    tts.save(filename)

    with open(filename, "rb") as f:
        audio_bytes = f.read()

    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
    <audio autoplay>
        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
    </audio>
    """
    components.html(audio_html, height=0)
    os.remove(filename)

# ---------------- UI ----------------
st.title("🩺 AI Healthcare Assistant")
st.write("Enter symptoms in **English or Tamil**")

user_input = st.text_input(
    "⌨️ Type your symptoms",
    key="unique_input"
)

# ---------------- PROCESS ----------------
if user_input:
    detected_lang = detect_language_safe(user_input)

    # Convert input to English ONLY for model
    model_input = (
        user_input
        if detected_lang == "en"
        else translator.translate(user_input, dest="en").text
    )

    # Emergency
    if emergency_check(model_input):
        response_en = (
            "This may be a medical emergency. "
            "Please go to the nearest hospital immediately."
        )
    else:
        tag = predict_class(model_input)
        response_en = get_response(tag)

    # Output language FIX (IMPORTANT)
    final_response = (
        response_en
        if detected_lang == "en"
        else translator.translate(response_en, dest="ta").text
    )

    st.success(f"🤖 Bot: {final_response}")

    # Speak ONLY in detected language
    speak_autoplay(final_response, detected_lang)

st.caption("⚠️ For educational use only. Not a medical diagnosis.")
