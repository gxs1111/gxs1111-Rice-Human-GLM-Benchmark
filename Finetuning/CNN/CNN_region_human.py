import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)
import random
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

DATA_FILE    = "./data/data1/human_region.csv"
OUTPUT_DIR   = "./output"

RANDOM_SEED  = 42
EPOCHS       = 20
LEARNING_RATE = 2e-5
BATCH_SIZE   = 16
DROPOUT_RATE = 0.5
MAX_SEQ_LEN  = 500
PATIENCE     = 3
NUM_TARGET_CLASSES = 3

RESULT_METRICS = os.path.join(OUTPUT_DIR, "cnn_region_human_3class_metrics.csv")
RESULT_CM      = os.path.join(OUTPUT_DIR, "cnn_region_human_3class_cm.txt")
RESULT_STATS   = os.path.join(OUTPUT_DIR, "cnn_region_human_3class_stats.txt")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Using CPU (no GPU detected)")


class RegionDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def sequence_to_onehot(seq, max_len=MAX_SEQ_LEN):
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    one_hot = np.zeros((4, max_len), dtype=np.float32)
    seq = seq.upper()
    for i, base in enumerate(seq[:max_len]):
        if base in mapping:
            one_hot[mapping[base], i] = 1.0
        else:
            one_hot[:, i] = 0.25
    return one_hot


def prepare_data(data_file):
    df = pd.read_csv(data_file)
    df['sequence'] = df['sequence'].astype(str).str.strip()
    df = df.dropna(subset=['sequence', 'label'])

    
    label_counts = df['label'].value_counts()
    print("\nLabel distribution:\n", label_counts)

    if len(label_counts) < NUM_TARGET_CLASSES:
        raise ValueError(f"Only {len(label_counts)} unique labels found, need at least {NUM_TARGET_CLASSES}")

    top_labels = label_counts.index[:NUM_TARGET_CLASSES].tolist()
    print(f"\nSelected top {NUM_TARGET_CLASSES} labels:", top_labels)

    
    df = df[df['label'].isin(top_labels)].copy()

    
    label_to_id = {lbl: idx for idx, lbl in enumerate(top_labels)}
    id_to_label = {idx: lbl for lbl, idx in label_to_id.items()}

    sequences = df['sequence'].tolist()
    labels_raw = df['label'].tolist()
    labels = [label_to_id[lbl] for lbl in labels_raw]

    print(f"\nFinal dataset: {len(sequences)} samples | Classes: {len(label_to_id)}")

    
    sequences_onehot = [sequence_to_onehot(seq) for seq in sequences]
    sequences_onehot = np.array(sequences_onehot)
    sequences_tensor = torch.tensor(sequences_onehot, dtype=torch.float32)
    labels_tensor    = torch.tensor(labels, dtype=torch.long)

    
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences_tensor, labels_tensor,
        test_size=0.2, random_state=RANDOM_SEED, stratify=labels_tensor
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )

    train_ds = RegionDataset(X_train, y_train)
    val_ds   = RegionDataset(X_val, y_val)
    test_ds  = RegionDataset(X_test, y_test)

    return train_ds, val_ds, test_ds, label_to_id, id_to_label


class RegionCNN(nn.Module):
    def __init__(self, num_classes):
        super(RegionCNN, self).__init__()
        self.conv1 = nn.Conv1d(4, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu  = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT_RATE)

        self.fc_input_dim = 256 * (MAX_SEQ_LEN // 8)
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class MemoryTimeTracker:
    def __init__(self):
        self.start_time = time.time()
        self.peak_mem_mib = 0.0

    def update(self):
        if torch.cuda.is_available():
            curr = torch.cuda.max_memory_allocated() / (1024 ** 2)
            self.peak_mem_mib = max(self.peak_mem_mib, curr)

    def get_stats(self):
        total_time = time.time() - self.start_time
        return total_time, self.peak_mem_mib


def train_model(model, train_loader, val_loader, device, epochs, patience, tracker):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_f1 = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, 'best_model.pth')
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())

        tracker.update()

        acc      = accuracy_score(val_true, val_preds)
        p_macro  = precision_score(val_true, val_preds, average='macro', zero_division=0)
        r_macro  = recall_score(val_true, val_preds, average='macro', zero_division=0)
        f1_macro = f1_score(val_true, val_preds, average='macro', zero_division=0)
        mcc      = matthews_corrcoef(val_true, val_preds)

        print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {train_loss:.4f} | "
              f"Val Acc: {acc:.4f} | P_macro: {p_macro:.4f} | "
              f"R_macro: {r_macro:.4f} | F1_macro: {f1_macro:.4f} | MCC: {mcc:.4f}")

        if f1_macro > best_val_f1:
            best_val_f1 = f1_macro
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
            print(f"  → Saved best model (Val F1_macro: {f1_macro:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break


def evaluate_model(model, test_loader, device, tracker, id_to_label):
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.cpu().numpy())

    tracker.update()

    acc      = accuracy_score(all_true, all_preds)
    p_macro  = precision_score(all_true, all_preds, average='macro', zero_division=0)
    r_macro  = recall_score(all_true, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_true, all_preds, average='macro', zero_division=0)
    mcc      = matthews_corrcoef(all_true, all_preds)
    cm       = confusion_matrix(all_true, all_preds)

    label_order = [id_to_label[i] for i in range(NUM_TARGET_CLASSES)]

    print("\n" + "="*70)
    print("Final Test Results – 3-class (Macro Average)")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Macro Precision: {p_macro:.4f}")
    print(f"Macro Recall   : {r_macro:.4f}")
    print(f"Macro F1       : {f1_macro:.4f}")
    print(f"MCC            : {mcc:.4f}")
    print("Label order    :", label_order)
    print("Confusion Matrix (rows=true, cols=pred):\n", cm)
    print("="*70)

    return {
        "accuracy": acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "mcc": mcc
    }, cm, label_order


def save_results(metrics, cm, total_time, peak_mem, label_order):
    df = pd.DataFrame([{
        "Model": "1D-CNN",
        "Setting": "3-class region",
        "Accuracy": f"{metrics['accuracy']:.4f}",
        "Precision_macro": f"{metrics['precision_macro']:.4f}",
        "Recall_macro": f"{metrics['recall_macro']:.4f}",
        "F1_macro": f"{metrics['f1_macro']:.4f}",
        "MCC": f"{metrics['mcc']:.4f}",
    }])
    df.to_csv(RESULT_METRICS, index=False)

    with open(RESULT_CM, "w", encoding="utf-8") as f:
        f.write("Label order: " + " | ".join(label_order) + "\n\n")
        f.write("Confusion Matrix:\n" + str(cm) + "\n")

    with open(RESULT_STATS, "w", encoding="utf-8") as f:
        f.write(f"Total running time: {total_time:.2f} seconds\n")
        f.write(f"Peak GPU memory   : {peak_mem:.2f} MiB\n")
        if peak_mem == 0:
            f.write("(No GPU detected)\n")

    print(f"\nResults saved to:")
    print(f"  • {RESULT_METRICS}")
    print(f"  • {RESULT_CM}")
    print(f"  • {RESULT_STATS}")


def main():
    tracker = MemoryTimeTracker()

    train_ds, val_ds, test_ds, label_to_id, id_to_label = prepare_data(DATA_FILE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    model = RegionCNN(NUM_TARGET_CLASSES).to(DEVICE)
    print(f"Model ready | Classes: {NUM_TARGET_CLASSES} | Train samples: {len(train_ds):,}")

    train_model(model, train_loader, val_loader, DEVICE, EPOCHS, PATIENCE, tracker)

    best_path = os.path.join(OUTPUT_DIR, 'best_model.pth')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        print(f"Loaded best model: {best_path}")
    else:
        print("Best model not found → using last checkpoint")

    metrics, cm, label_order = evaluate_model(model, test_loader, DEVICE, tracker, id_to_label)

    total_time, peak_mem = tracker.get_stats()
    save_results(metrics, cm, total_time, peak_mem, label_order)

    print("\nDone.")


if __name__ == '__main__':
    main()