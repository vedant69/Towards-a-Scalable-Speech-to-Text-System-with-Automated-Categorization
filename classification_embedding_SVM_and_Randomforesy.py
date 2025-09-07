import numpy as np
from pymongo import MongoClient
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN


def main():

    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    transcripts_col = db["transcripts"]
    embeddings_col = db["transcripts_embeddings"]

    transcripts_docs = list(transcripts_col.find({
        "label": {"$exists": True, "$ne": None},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(transcripts_docs)} transcripts with labels.")

    # Build a mapping from audio_filename to label
    label_map = {doc["audio_filename"]: doc["label"] for doc in transcripts_docs if "audio_filename" in doc}

    # Loading embedding docs
    embeddings_docs = list(embeddings_col.find({
        "embedding": {"$exists": True},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(embeddings_docs)} embedding docs.")

    # Joining Data on audio_filename
    X_data, y_data, join_keys = [], [], []
    for ed in embeddings_docs:
        key = ed["audio_filename"]
        if key in label_map:
            X_data.append(ed["embedding"])
            y_data.append(label_map[key])
            join_keys.append(key)

    X_data = np.array(X_data)
    y_data = np.array(y_data)
    print(f"Number of matched samples after joining on audio_filename: {len(X_data)}")

    if len(X_data) == 0:
        print("No matched data found. Check that audio_filename values match across collections!")
        return

    # Feature Scaling
    scaler = StandardScaler()
    X_data = scaler.fit_transform(X_data)

    # Handle Class Imbalance with SMOTE
    unique_classes, class_counts = np.unique(y_data, return_counts=True)
    min_class_count = np.min(class_counts)

    if min_class_count > 1:  # Ensure enough samples for SMOTE
        try:
            if min_class_count >= 6:
                smote = SMOTE(random_state=168, k_neighbors=5)
            elif min_class_count >= 3:
                smote = BorderlineSMOTE(random_state=168, k_neighbors=2)
            else:
                smote = ADASYN(random_state=168, n_neighbors=1)

            X_data, y_data = smote.fit_resample(X_data, y_data)
            print(f"Dataset size after resampling: {len(X_data)}")

        except ValueError as e:
            print(f"SMOTE failed: {e}. Skipping resampling.")
    else:
        print("Skipping resampling due to very small dataset.")

    # Cross-Validation Setup
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=168)

    # Hyperparameter Tuning for SVM
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
        'kernel': ['rbf']
    }

    grid_search = GridSearchCV(SVC(), param_grid, cv=cv, scoring='accuracy', verbose=1, n_jobs=-1)
    grid_search.fit(X_data, y_data)

    best_svm = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.3f}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.25, random_state=168)

    # Train Optimized SVM Classifier
    best_svm.fit(X_train, y_train)
    y_pred_svm = best_svm.predict(X_test)

    print("\nSVM Classification Report:")
    print(classification_report(y_test, y_pred_svm))
    print(f"SVM Accuracy: {accuracy_score(y_test, y_pred_svm):.3f}")

    # Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=200, random_state=168)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, y_pred_rf))
    print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.3f}")

    # -Store Predictions in MongoDB
    y_all_pred = best_svm.predict(X_data)
    for i, key in enumerate(join_keys):
        transcripts_col.update_one(
            {"audio_filename": key},
            {"$set": {"predicted_label": y_all_pred[i]}}
        )
    print("\nPredictions stored in transcripts under 'predicted_label'.")


if __name__ == "__main__":
    main()
