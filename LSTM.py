import numpy as np
from pymongo import MongoClient
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, SpatialDropout1D, Bidirectional, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import time


def load_glove_embeddings(glove_path, tokenizer, max_words, embedding_dim=100):
    if not os.path.exists(glove_path):
        print(f" GloVe file not found at: {glove_path}")
        exit()

    print("Loading GloVe embeddings... (this might take a while)")
    embedding_index = {}

    with open(glove_path, encoding="utf8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            embedding_index[word] = np.array(values[1:], dtype="float32")

    # Create embedding matrix
    word_index = tokenizer.word_index
    embedding_matrix = np.zeros((max_words, embedding_dim))
    for word, i in word_index.items():
        if i < max_words and word in embedding_index:
            embedding_matrix[i] = embedding_index[word]

    print("✅ GloVe embeddings loaded successfully!")
    return embedding_matrix


def main():
    start_time = time.time()

    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]
    transcripts_col = db["transcripts"]

    # Load labeled transcripts
    transcripts_docs = list(transcripts_col.find({
        "label": {"$exists": True, "$ne": None},
        "transcript": {"$exists": True}
    }))

    print(f" Found {len(transcripts_docs)} transcripts with labels.")

    # Extract text and labels
    texts = [doc["transcript"] for doc in transcripts_docs]
    labels = [doc["label"] for doc in transcripts_docs]

    # Encode Labels
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    print("✅ Label Mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

    # Tokenize & Convert to Sequences
    max_words = 5000
    max_length = 200

    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    X_data = pad_sequences(sequences, maxlen=max_length, padding="post", truncating="post")

    y_data = np.array(labels)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=168
    )

    # Load Pretrained GloVe Embeddings
    glove_path = r"D:\Master thesis\transcript\transcript2\Transcript_generation\glove.6B.100d.txt"
    embedding_dim = 100
    embedding_matrix = load_glove_embeddings(glove_path, tokenizer, max_words, embedding_dim)

    #  Define Optimized LSTM Model
    model = Sequential([
        Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_length,
                  weights=[embedding_matrix], trainable=True),  # Fine-tune GloVe embeddings
        SpatialDropout1D(0.2),
        LSTM(128, return_sequences=True),
        LSTM(64),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.summary()

    # Learning Rate Scheduler
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.0001)

    # Train Model (10 Epochs, Larger Batch Size)
    history = model.fit(X_train, y_train, epochs=10, batch_size=128, validation_data=(X_test, y_test),
                        callbacks=[reduce_lr])

    # Evaluate Model
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"✅ Test Accuracy: {accuracy:.3f}")

    # Store Predictions in MongoDB
    y_pred = model.predict(X_data).argmax(axis=1)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    for i, doc in enumerate(transcripts_docs):
        transcripts_col.update_one(
            {"_id": doc["_id"]},
            {"$set": {"predicted_label_lstm": y_pred_labels[i]}}
        )

    print("✅ Predictions stored in transcripts under 'predicted_label_lstm'.")

    end_time = time.time()
    print(f"🚀 Total Execution Time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()