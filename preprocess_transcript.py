import re
import nltk
import gridfs
import tempfile
from pymongo import MongoClient
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


def preprocess_text(text: str, use_lemmatization: bool = True) -> str:

    # 1. Lowercase the text
    text = text.lower()

    # 2. Remove punctuation & non-alphanumeric characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # 3. Tokenize text
    tokens = nltk.word_tokenize(text)

    # 4. Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]

    # 5. Apply stemming or lemmatization
    if use_lemmatization:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
    else:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]

    # 6. Re-join tokens and remove extra whitespace
    processed_text = " ".join(tokens)
    processed_text = re.sub(r"\s+", " ", processed_text).strip()

    return processed_text


def main():

    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    transcripts_col = db["transcripts"]
    preprocessed_col = db["preprocessed_transcripts"]

    total_docs = transcripts_col.count_documents({})
    print(f"Found {total_docs} documents in transcripts collection.")

    if total_docs == 0:
        print("No transcripts found. Exiting.")
        return

    count_processed = 0
    for doc in transcripts_col.find({}):
        doc_id = doc["_id"]
        audio_filename = doc.get("audio_filename", "unknown_filename")
        transcript_text = doc.get("transcript", "")

        if not transcript_text.strip():
            print(f"Skipping empty transcript for doc ID: {doc_id}")
            continue

        # Check for duplicate
        existing_doc = preprocessed_col.find_one({"original_transcript_id": doc_id})
        if existing_doc:
            print(f"Transcript for doc ID: {doc_id} already exists. Skipping...")
            continue

        # Preprocess the transcript
        processed_text = preprocess_text(transcript_text, use_lemmatization=True) # true for lemmatization and false for stemming

        # Storing the preprocessed transcript
        preprocessed_col.insert_one({
            "original_transcript_id": doc_id,
            "audio_filename": audio_filename,
            "original_text": transcript_text,
            "preprocessed_text": processed_text
        })
        print(f"Inserted new preprocessed doc for ID: {doc_id}, filename: {audio_filename}")
        count_processed += 1

    print(f"\nDone. Processed {count_processed} transcript(s).")


if __name__ == "__main__":
    main()
