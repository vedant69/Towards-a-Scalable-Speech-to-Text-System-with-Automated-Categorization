import numpy as np
from pymongo import MongoClient

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler
import collections


# -----------------------
# 1) PyTorch Dataset
# -----------------------
class EmbeddingDataset(Dataset):
    def __init__(self, X, y):
        """
        X: np.array of shape (num_samples, embedding_dim)
        y: np.array of shape (num_samples,) containing integer labels
        """
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x_tensor = torch.tensor(self.X[idx], dtype=torch.float32)
        y_tensor = torch.tensor(self.y[idx], dtype=torch.long)
        return x_tensor, y_tensor


# -----------------------
# 2) CNN + LSTM Model with Dropout
# -----------------------
class CNNLSTM(nn.Module):
    """
    A CNN+LSTM model for 1D embeddings:
    - 1D Conv -> ReLU -> 1D Pool
    - Rearrange to (batch, seq_len, channels)
    - LSTM over time dimension
    - Final Linear for classification
    """

    def __init__(self, input_dim, num_classes, lstm_hidden_dim=128, dropout_rate=0.3):
        super(CNNLSTM, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)

        self.lstm_hidden_dim = lstm_hidden_dim

        # You can add dropout to the LSTM if num_layers>1, but here we’ll just use a single layer + manual dropout
        self.lstm = nn.LSTM(input_size=32, hidden_size=lstm_hidden_dim, batch_first=True)

        # Add dropout after the LSTM’s final hidden state
        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(lstm_hidden_dim, num_classes)

    def forward(self, x):
        # x shape: (batch_size, input_dim)
        x = x.unsqueeze(1)  # -> (batch_size, 1, input_dim)

        x = self.conv1(x)  # -> (batch_size, 32, input_dim)
        x = self.relu(x)
        x = self.pool(x)  # -> (batch_size, 32, input_dim // 2)

        # Transpose to (batch_size, seq_len, channels) for LSTM
        x = x.transpose(1, 2)  # (batch_size, input_dim//2, 32)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        # h_n is (num_layers, batch, hidden_size). We only need the final layer:
        last_hidden = h_n[-1]  # (batch_size, hidden_size)

        # Dropout before final classification
        last_hidden = self.dropout(last_hidden)

        logits = self.fc(last_hidden)
        return logits


def main():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["transcript"]

    transcripts_col = db["transcripts"]
    embeddings_col = db["transcripts_embeddings"]

    # ----------------------------------------------------------
    # 1) Load Labeled Transcripts + Embeddings from Mongo
    # ----------------------------------------------------------
    transcripts_docs = list(transcripts_col.find({
        "label": {"$exists": True, "$ne": None},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(transcripts_docs)} transcripts with labels.")

    # Build a mapping from audio_filename -> label (could be string)
    label_map = {
        doc["audio_filename"]: doc["label"]
        for doc in transcripts_docs if "audio_filename" in doc
    }

    # Load embeddings
    embeddings_docs = list(embeddings_col.find({
        "embedding": {"$exists": True},
        "audio_filename": {"$exists": True}
    }))
    print(f"Found {len(embeddings_docs)} embedding docs.")

    # Join data on 'audio_filename'
    X_data, y_data, join_keys = [], [], []
    for ed in embeddings_docs:
        key = ed["audio_filename"]
        if key in label_map:
            X_data.append(ed["embedding"])
            y_data.append(label_map[key])  # might be string
            join_keys.append(key)

    X_data = np.array(X_data, dtype=float)  # Ensure numeric
    y_data = np.array(y_data, dtype=object)  # Keep as object type for now
    print(f"Number of matched samples after joining: {len(X_data)}")
    if len(X_data) == 0:
        print("No matched data found. Check audio_filename values!")
        return

    # ----------------------------------------------------------
    # 2) Encode String Labels -> Integer IDs
    # ----------------------------------------------------------
    unique_labels = np.unique(y_data)
    label_to_index = {lab: idx for idx, lab in enumerate(unique_labels)}
    index_to_label = {idx: lab for lab, idx in label_to_index.items()}

    y_data_int = np.array([label_to_index[label] for label in y_data], dtype=np.int64)

    # Print distribution in full dataset
    full_counts = collections.Counter(y_data_int)
    print("Full dataset label distribution:", dict(full_counts))

    # ----------------------------------------------------------
    # 3) Feature Scaling + Optional PCA
    # ----------------------------------------------------------
    scaler = StandardScaler()
    X_data = scaler.fit_transform(X_data)

    # Example: Use PCA to reduce dimensionality (adjust n_components as needed)
    # If your embedding_dim is already small, you may skip or reduce the components
    pca = PCA(n_components=50)  # or another suitable value
    X_data = pca.fit_transform(X_data)

    # ----------------------------------------------------------
    # 4) Train/Test Split BEFORE Oversampling
    # ----------------------------------------------------------
    X_train, X_test, y_train, y_test, keys_train, keys_test = train_test_split(
        X_data, y_data_int, join_keys,
        test_size=0.30,
        random_state=168,
        stratify=y_data_int
    )
    print(f"Train size before oversampling: {len(X_train)} | Test size: {len(X_test)}")

    # Print distribution in train/test sets
    train_counts = collections.Counter(y_train)
    test_counts = collections.Counter(y_test)
    print("Train set label distribution:", dict(train_counts))
    print("Test set label distribution:", dict(test_counts))

    # ----------------------------------------------------------
    # 5) Oversampling (SMOTE or fallback to RandomOverSampler)
    # ----------------------------------------------------------
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = np.min(class_counts)

    def pick_smote(n):
        if n >= 6:
            return SMOTE(random_state=168, k_neighbors=5)
        elif n >= 3:
            return BorderlineSMOTE(random_state=168, k_neighbors=2)
        else:
            return ADASYN(random_state=168, n_neighbors=1)

    oversampled_ok = False
    if min_class_count > 1:
        try:
            smote = pick_smote(min_class_count)
            X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
            oversampled_ok = True
            print(f"SMOTE succeeded. Train size after SMOTE: {len(X_train_sm)}")
        except ValueError as e:
            print(f"SMOTE failed: {e}")
    else:
        print("Skipping SMOTE due to very small dataset.")

    # If SMOTE wasn't used, fallback to RandomOverSampler
    if not oversampled_ok:
        ros = RandomOverSampler(random_state=168)
        X_train_sm, y_train_sm = ros.fit_resample(X_train, y_train)
        print(f"Used RandomOverSampler. Train size after oversampling: {len(X_train_sm)}")

    # ----------------------------------------------------------
    # 6) Weighted Cross Entropy
    #    (Weights based on the distribution AFTER oversampling
    #    is usually less necessary, but shown here for demonstration.)
    # ----------------------------------------------------------
    # If you prefer weighting by the ORIGINAL distribution, change the counter to train_counts.
    new_counts = collections.Counter(y_train_sm)
    total_samples = sum(new_counts.values())
    class_weights = []
    for i in range(len(unique_labels)):
        class_count = new_counts[i]
        # Inverse weighting: bigger weight if class_count is smaller
        weight = total_samples / float(class_count)
        class_weights.append(weight)

    class_weights = torch.FloatTensor(class_weights)

    # ----------------------------------------------------------
    # 7) PyTorch Setup + Model + Early Stopping
    # ----------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = EmbeddingDataset(X_train_sm, y_train_sm)
    test_dataset = EmbeddingDataset(X_test, y_test)

    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    num_classes = len(unique_labels)
    model = CNNLSTM(input_dim, num_classes, lstm_hidden_dim=128, dropout_rate=0.3).to(device)

    # Weighted loss
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    # Smaller LR
    optimizer = torch.optim.NAdam(model.parameters(), lr=0.001)

    # Early stopping params
    num_epochs = 20
    patience = 5
    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)

        avg_train_loss = total_loss / len(train_dataset)

        # ----------------------------
        # Evaluate on Test Set Each Epoch for Early Stopping
        # ----------------------------
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                test_loss += loss.item() * X_batch.size(0)

        avg_test_loss = test_loss / len(test_dataset)

        # Print progress
        print(f"Epoch [{epoch + 1}/{num_epochs}] - "
              f"Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

        # Check for improvement
        if avg_test_loss < best_val_loss:
            best_val_loss = avg_test_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after epoch {epoch + 1}")
            break

    # ----------------------------------------------------------
    # Final Evaluation on Test Set
    # ----------------------------------------------------------
    model.eval()
    test_preds = []
    test_labels = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            _, preds = torch.max(outputs, 1)

            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(y_batch.cpu().numpy())

    print("\nCNN+LSTM Classification Report (Test Set):")
    print(classification_report(test_labels, test_preds))
    print(f"Accuracy: {accuracy_score(test_labels, test_preds):.3f}")

    # ----------------------------------------------------------
    # 9) Store Predictions for ALL Data (Optional)
    # ----------------------------------------------------------
    full_dataset = EmbeddingDataset(X_data, y_data_int)
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    all_preds_full = []

    with torch.no_grad():
        for X_batch, _ in full_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            _, preds = torch.max(outputs, 1)
            all_preds_full.extend(preds.cpu().numpy())

    # Convert int predictions -> original string labels
    for i, key in enumerate(join_keys):
        predicted_idx = all_preds_full[i]
        predicted_str = index_to_label[predicted_idx]
        transcripts_col.update_one(
            {"audio_filename": key},
            {"$set": {"predicted_label": predicted_str}}
        )

    print("Stored CNN+LSTM predictions (string labels) in 'predicted_label' field.")


if __name__ == "__main__":
    main()
