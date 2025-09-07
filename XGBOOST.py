import numpy as np
from pymongo import MongoClient
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

def main():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    transcripts_col = db["transcripts"]
    features_col = db["transcripts_features"]

    transcripts_docs = list(transcripts_col.find({
        "label": {"$exists": True, "$ne": None},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(transcripts_docs)} transcripts with labels.")

    label_map = {doc["audio_filename"]: doc["label"] for doc in transcripts_docs if "audio_filename" in doc}

    # Load feature docs
    features_docs = list(features_col.find({
        "tfidf_features": {"$exists": True},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(features_docs)} feature docs.")

    # Build a global vocabulary from all TF-IDF dictionaries
    vocab_set = set()
    for fd in features_docs:
        vocab_set.update(fd["tfidf_features"].keys())
    vocab_list = sorted(list(vocab_set))
    term_index = {term: i for i, term in enumerate(vocab_list)}

    # Construct X (feature matrix) and y (labels) using audio_filename as join key
    X_data, y_data, join_keys = [], [], []

    for fd in features_docs:
        join_key = fd.get("audio_filename")
        if not join_key or join_key not in label_map:
            continue  # Skip if there is no matching label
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
    print(f"Number of matched samples after joining on audio_filename: {len(X_data)}")

    if len(X_data) == 0:
        print("No matched data found. Please check that audio_filename values match across collections!")
        return

    # Encode Labels as Integers for XGBoost
    label_encoder = LabelEncoder()
    y_data = label_encoder.fit_transform(y_data)  # Convert string labels into integers

    # Print class mapping for debugging
    print("Label Mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.20, random_state=42
    )

    # --- 8. Hyperparameter Tuning for XGBoost ---
    param_grid = {
        'n_estimators': [400],
        'max_depth': [7],
        'learning_rate': [0.01],
        'subsample': [0.8],
        'colsample_bytree': [0.8]
    }

    xgb_model = XGBClassifier(
        objective="multi:softmax",
        num_class=len(label_encoder.classes_),
        eval_metric="logloss"
    )

    grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    print("Best hyperparameters found:", grid_search.best_params_)
    best_clf = grid_search.best_estimator_

    # Evaluate the Model
    y_pred = best_clf.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.3f}")

    # Convert Predictions Back to Original Labels Before Storing
    y_all_pred = best_clf.predict(X_data)
    y_all_pred_labels = label_encoder.inverse_transform(y_all_pred)

    for i, key in enumerate(join_keys):
        transcripts_col.update_one(
            {"audio_filename": key},
            {"$set": {"predicted_label": y_all_pred_labels[i]}}
        )

    print("\nPredictions stored in transcripts under 'predicted_label'.")

if __name__ == "__main__":
    main()
