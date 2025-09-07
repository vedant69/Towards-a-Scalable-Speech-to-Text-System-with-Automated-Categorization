import re
import sys
import numpy as np
from pymongo import MongoClient
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sentence_transformers import SentenceTransformer
import spacy
from gensim.models import Word2Vec

def option_bag_of_words(docs, corpus, features_col):
    # Bag-of-Words using CountVectorizer
    print("\n[Feature] Bag-of-Words Extraction")
    vectorizer = CountVectorizer()
    X_bow = vectorizer.fit_transform(corpus)
    bow_feature_names = vectorizer.get_feature_names_out()
    print(f"Bag-of-Words learned {len(bow_feature_names)} terms.")

    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "bow_features" in existing:
            print(f"BoW for doc {doc_id} already exists. Skipping...")
            continue

        row = X_bow.getrow(i).tocoo()
        bow_dict = {bow_feature_names[word_idx]: int(count_val) for word_idx, count_val in zip(row.col, row.data)}
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "bow_features": bow_dict}},
            upsert=True
        )
    print("Bag-of-Words features upserted successfully.")

def option_tfidf(docs, corpus, features_col):
    # TF-IDF (unigrams)
    print("\n[Feature] TF-IDF Extraction")
    tfidf_vectorizer = TfidfVectorizer()
    X_tfidf = tfidf_vectorizer.fit_transform(corpus)
    tfidf_feature_names = tfidf_vectorizer.get_feature_names_out()
    print(f"TF-IDF vectorizer learned {len(tfidf_feature_names)} terms.")

    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "tfidf_features" in existing:
            print(f"TF-IDF for doc {doc_id} already exists. Skipping...")
            continue

        row = X_tfidf.getrow(i).tocoo()
        tfidf_dict = {tfidf_feature_names[word_idx]: float(tfidf_val) for word_idx, tfidf_val in zip(row.col, row.data)}
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "tfidf_features": tfidf_dict}},
            upsert=True
        )
    print("TF-IDF features upserted successfully.")

def option_spacy_ner(docs, corpus, features_col):
    # Named Entity Recognition with spaCy.

    print("\n[Feature] Named Entity Recognition (spaCy)")
    nlp = spacy.load("en_core_web_sm")
    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "named_entities" in existing:
            print(f"Named entities for doc {doc_id} already exist. Skipping...")
            continue

        text = corpus[i]
        spacy_doc = nlp(text)
        entities = [(ent.text, ent.label_) for ent in spacy_doc.ents]
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "named_entities": entities}},
            upsert=True
        )
    print("Named entities upserted successfully.")

def option_filtered_spacy_ner(docs, corpus, features_col):
    # Filtered NER Extraction (PERSON and ORG).

    print("\n[Feature] Filtered NER Extraction (PERSON and ORG)")
    nlp = spacy.load("en_core_web_sm")
    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "filtered_named_entities" in existing:
            print(f"Filtered NER for doc {doc_id} already exists. Skipping...")
            continue

        text = corpus[i]
        spacy_doc = nlp(text)
        filtered_entities = [(ent.text, ent.label_) for ent in spacy_doc.ents if ent.label_ in {"PERSON", "ORG"}]
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "filtered_named_entities": filtered_entities}},
            upsert=True
        )
    print("Filtered NER entities upserted successfully.")

def option_word2vec(docs, corpus, features_col):
    # Word2Vec (average vector per doc).

    print("\n[Feature] Word2Vec Embeddings (gensim)")
    tokenized_docs = [text.split() for text in corpus]
    w2v_model = Word2Vec(tokenized_docs, vector_size=100, min_count=1, workers=4)
    print("Trained Word2Vec model with vector_size=100 on your corpus.")
    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "word2vec_vector" in existing:
            print(f"Word2Vec for doc {doc_id} already exists. Skipping...")
            continue

        tokens = tokenized_docs[i]
        vectors = [w2v_model.wv[tok] for tok in tokens if tok in w2v_model.wv]
        avg_vec = np.mean(vectors, axis=0).tolist() if vectors else []
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "word2vec_vector": avg_vec}},
            upsert=True
        )
    print("Word2Vec average vectors upserted successfully.")

def option_huggingface_embeddings(docs, corpus, embeddings_col):
    # Sentence Embeddings (Hugging Face).

    print("\n[Feature] Sentence Embeddings (Hugging Face)")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = model.encode(corpus, convert_to_numpy=True)
    print(f"Computed sentence embeddings with shape {embeddings.shape}.")
    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = embeddings_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "embedding" in existing:
            print(f"Sentence embedding for doc {doc_id} already exists. Skipping...")
            continue

        embed_vec = embeddings[i].tolist()
        embeddings_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "embedding": embed_vec}},
            upsert=True
        )
    print("Hugging Face embeddings upserted successfully.")

def full_topic_distribution(doc_bow, lda_model, num_topics):

    distribution = [0.0] * num_topics
    for topic, prob in lda_model.get_document_topics(doc_bow):
        distribution[topic] = float(prob)
    return distribution

def option_topic_modeling(docs, corpus, features_col, num_topics=5, passes=10):
    # Topic Modeling using LDA (gensim).

    print("\n[Feature] Topic Modeling with LDA")
    tokenized_docs = [text.split() for text in corpus]
    from gensim import corpora, models
    dictionary = corpora.Dictionary(tokenized_docs)
    corpus_bow = [dictionary.doc2bow(tokens) for tokens in tokenized_docs]
    lda_model = models.LdaModel(corpus_bow, num_topics=num_topics, id2word=dictionary, passes=passes)
    print(f"Trained LDA model with {num_topics} topics.")
    for i, doc in enumerate(docs):
        doc_id = doc["_id"]
        filename = doc.get("audio_filename", "unknown_filename")
        existing = features_col.find_one({"original_preprocessed_id": doc_id})
        if existing and "topic_distribution" in existing:
            print(f"Topic distribution for doc {doc_id} already exists. Skipping...")
            continue

        doc_bow = corpus_bow[i]
        topic_distribution = full_topic_distribution(doc_bow, lda_model, num_topics)
        features_col.update_one(
            {"original_preprocessed_id": doc_id},
            {"$set": {"audio_filename": filename, "topic_distribution": topic_distribution}},
            upsert=True
        )
    print("Topic distributions upserted successfully.")

def main():

    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]  # Database containing preprocessed transcripts

    preprocessed_col = db["preprocessed_transcripts"]
    features_col = db["transcripts_features"]     # For BoW, TF-IDF, NER, Word2Vec, LDA, etc.
    embeddings_col = db["transcripts_embeddings"]   # For Hugging Face sentence embeddings

    docs_cursor = list(preprocessed_col.find({}))
    num_docs = len(docs_cursor)
    print(f"Found {num_docs} preprocessed transcripts.")

    if num_docs == 0:
        print("No preprocessed transcripts found. Exiting.")
        return

    corpus = [doc["preprocessed_text"] for doc in docs_cursor]

    option_bag_of_words(docs_cursor, corpus, features_col)
    option_tfidf(docs_cursor, corpus, features_col)
    option_spacy_ner(docs_cursor, corpus, features_col)
    option_filtered_spacy_ner(docs_cursor, corpus, features_col)
    option_word2vec(docs_cursor, corpus, features_col)
    option_huggingface_embeddings(docs_cursor, corpus, embeddings_col)
    option_topic_modeling(docs_cursor, corpus, features_col)

    print("\nAll features extracted successfully. Missing features were added while existing features were skipped.")

if __name__ == "__main__":
    main()
