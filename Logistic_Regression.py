import numpy as np
from pymongo import MongoClient
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from scipy.stats import uniform

def main():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    transcripts_col = db["transcripts"]
    features_col = db["transcripts_features"]

    # Load labeled transcripts
    transcripts_docs = list(transcripts_col.find({
        "label": {"$exists": True, "$ne": None},
        "audio_filename": {"$exists": True}
    }))
    print(f"✅ Found {len(transcripts_docs)} transcripts with labels.")

    # Build a mapping from audio_filename to label.
    label_map = {doc["audio_filename"]: doc["label"] for doc in transcripts_docs if "audio_filename" in doc}

    # Load feature docs
    features_docs = list(features_col.find({
        "tfidf_features": {"$exists": True},
        "audio_filename": {"$exists": True}
    }))
    print(f"✅ Found {len(features_docs)} feature docs.")

    # Build a global vocabulary from all TF-IDF dictionaries
    vocab_set = set()
    for fd in features_docs:
        vocab_set.update(fd["tfidf_features"].keys())
    vocab_list = sorted(list(vocab_set))
    term_index = {term: i for i, term in enumerate(vocab_list)}

    # Construct X (feature matrix) and y (labels)
    X_data, y_data, join_keys = [], [], []

    for fd in features_docs:
        join_key = fd.get("audio_filename")
        if not join_key or join_key not in label_map:
            continue
        tfidf_dict = fd["tfidf_features"]
        vec = np.zeros(len(vocab_list), dtype=np.float32)
        for term, score in tfidf_dict.items():
            if term in term_index:
                vec[term_index[term]] = float(score)
        X_data.append(vec)
        y_data.append(label_map[join_key])
        join_keys.append(join_key)

    X_data = np.array(X_data)
    y_data = np.array(y_data)

    print(f"✅ Number of matched samples: {len(X_data)}")

    if len(X_data) == 0:
        print("No matched data found.")
        return

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.25, random_state=168
    )

    # Handle Class Imbalance using SMOTE
    smote = SMOTE(k_neighbors=1, random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # Hyperparameter Tuning with RandomizedSearchCV
    param_distributions = {
        'C': uniform(0.0001, 10)
    }

    base_clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    random_search = RandomizedSearchCV(base_clf, param_distributions, n_iter=10, cv=5, scoring='accuracy', n_jobs=-1)
    random_search.fit(X_train, y_train)

    print("✅ Best Hyperparameters Found:", random_search.best_params_)
    best_clf = random_search.best_estimator_

    # Evaluate the Model
    y_pred = best_clf.predict(X_test)
    print("\n🔹 Classification Report:")
    print(classification_report(y_test, y_pred))
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Overall Accuracy: {accuracy:.3f}")

    # Cross-Validation Score
    cv_scores = cross_val_score(best_clf, X_train, y_train, cv=5, scoring='accuracy')
    print(f"✅ Cross-Validation Accuracy: {cv_scores.mean():.3f}")

    y_all_pred = best_clf.predict(X_data)
    for i, key in enumerate(join_keys):
        transcripts_col.update_one(
            {"audio_filename": key},
            {"$set": {"predicted_label": y_all_pred[i]}}
        )

    print("Predictions stored in transcripts under 'predicted_label'.")

if __name__ == "__main__":
    main()
