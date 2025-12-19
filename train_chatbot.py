import json
import random
import pickle
import numpy as np
import nltk

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam

nltk.download("punkt")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

with open("intents.json", encoding="utf-8") as f:
    intents = json.load(f)

words = []
classes = []
documents = []

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        tokens = nltk.word_tokenize(pattern)
        words.extend(tokens)
        documents.append((tokens, intent["tag"]))
        if intent["tag"] not in classes:
            classes.append(intent["tag"])

words = sorted(set([lemmatizer.lemmatize(w.lower()) for w in words if w.isalnum()]))
classes = sorted(set(classes))

pickle.dump(words, open("words.pkl", "wb"))
pickle.dump(classes, open("classes.pkl", "wb"))

training = []

for doc in documents:
    bag = [1 if w in [lemmatizer.lemmatize(x.lower()) for x in doc[0]] else 0 for w in words]
    output = [0] * len(classes)
    output[classes.index(doc[1])] = 1
    training.append((bag, output))

random.shuffle(training)

train_x = np.array([x[0] for x in training])
train_y = np.array([x[1] for x in training])

model = Sequential([
    Input(shape=(len(train_x[0]),)),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(len(train_y[0]), activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_x, train_y, epochs=150, batch_size=5, verbose=1)
model.save("chatbot_model.h5")

print("✅ Model trained successfully")
