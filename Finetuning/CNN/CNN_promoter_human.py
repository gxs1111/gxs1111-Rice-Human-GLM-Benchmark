import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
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
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


PROMOTER_FILE    = "./data/data1/human_promoter_20000.fasta"
NONPROMOTER_FILE = "./data/data1/human_nonpromoter_20000.fasta"
OUTPUT_DIR       = "./output"

RANDOM_SEED = 42
EPOCHS      = 20
LEARNING_RATE = 2e-5
BATCH_SIZE  = 16
DROPOUT_RATE = 0.5
MAX_SEQ_LEN = 500
PATIENCE    = 3


RESULT_CSV   = os.path.join(OUTPUT_DIR, "cnn_promoter_human_metrics.csv")
RESULT_CM    = os.path.join(OUTPUT_DIR, "cnn_promoter_human_cm.txt")
RESULT_STATS = os.path.join(OUTPUT_DIR, "cnn_promoter_human_stats.txt")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not torch.cuda.is_available():
    print("CUDA is not available. Running on CPU.")
    DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device("cuda:0")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

class PromoterDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def read_fasta(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist")
    sequences = []
    with open(file_path, 'r') as f:
        seq = ''
        for line in f:
            if line.startswith('>'):
                if seq:
                    sequences.append(seq.upper())
                    seq = ''
            else:
                seq += line.strip()
        if seq:
            sequences.append(seq.upper())
    return sequences


def sequence_to_onehot(seq, max_len=MAX_SEQ_LEN):
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    one_hot = np.zeros((4, max_len), dtype=np.float32)
    for i, base in enumerate(seq[:max_len]):
        if base in mapping:
            one_hot[mapping[base], i] = 1.0
        else:
            one_hot[:, i] = 0.25
    return one_hot


def prepare_data(promoter_file, nonpromoter_file):
    promoter_seqs = read_fasta(promoter_file)
    nonpromoter_seqs = read_fasta(nonpromoter_file)

    print(f"Promoters  : {len(promoter_seqs):6d}")
    print(f"Non-promoters: {len(nonpromoter_seqs):6d}")

    promoter_labels   = [1] * len(promoter_seqs)
    nonpromoter_labels = [0] * len(nonpromoter_seqs)

    sequences = promoter_seqs + nonpromoter_seqs
    labels    = promoter_labels + nonpromoter_labels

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

    train_dataset = PromoterDataset(X_train, y_train)
    val_dataset   = PromoterDataset(X_val, y_val)
    test_dataset  = PromoterDataset(X_test, y_test)

    return train_dataset, val_dataset, test_dataset


class PromoterCNN(nn.Module):
    def __init__(self):
        super(PromoterCNN, self).__init__()
        self.conv1 = nn.Conv1d(4, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu  = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT_RATE)

        
        self.fc_input_dim = 256 * (MAX_SEQ_LEN // 8)
        self.fc1 = nn.Linear(self.fc_input_dim, 128)
        self.fc2 = nn.Linear(128, 2)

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
            current = torch.cuda.max_memory_allocated() / (1024 ** 2)
            self.peak_mem_mib = max(self.peak_mem_mib, current)

    def get_stats(self):
        total_time = time.time() - self.start_time
        return total_time, self.peak_mem_mib


def train_model(model, train_loader, val_loader, device, epochs=EPOCHS, patience=PATIENCE, tracker=None):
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
        val_preds = []
        val_labels_list = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_labels_list.extend(labels.numpy())

        val_acc      = accuracy_score(val_labels_list, val_preds)
        val_precision = precision_score(val_labels_list, val_preds, zero_division=0)
        val_recall    = recall_score(val_labels_list, val_preds, zero_division=0)
        val_f1        = f1_score(val_labels_list, val_preds, zero_division=0)
        val_mcc       = matthews_corrcoef(val_labels_list, val_preds)

        if tracker:
            tracker.update()

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | P: {val_precision:.4f} | "
              f"R: {val_recall:.4f} | F1: {val_f1:.4f} | MCC: {val_mcc:.4f}")

        with open(os.path.join(OUTPUT_DIR, 'training_log.txt'), 'a') as f:
            f.write(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | F1: {val_f1:.4f} | MCC: {val_mcc:.4f}\n")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
            print(f"  → New best model saved (Val F1: {val_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break


def evaluate_model(model, test_loader, device, tracker=None):
    model.eval()
    test_preds = []
    test_labels_list = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_preds.extend(preds.cpu().numpy())
            test_labels_list.extend(labels.numpy())

    if tracker:
        tracker.update()

    acc      = accuracy_score(test_labels_list, test_preds)
    precision = precision_score(test_labels_list, test_preds, zero_division=0)
    recall    = recall_score(test_labels_list, test_preds, zero_division=0)
    f1        = f1_score(test_labels_list, test_preds, zero_division=0)
    mcc       = matthews_corrcoef(test_labels_list, test_preds)
    cm        = confusion_matrix(test_labels_list, test_preds)

    print("\n" + "="*60)
    print("Final Test Results")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")
    print(f"MCC       : {mcc:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print("="*60)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc
    }, cm


def save_final_results(metrics, cm, total_time, peak_mem):
    
    df = pd.DataFrame([{
        "Model": "PromoterCNN",
        "Setting": "Trained",
        "Accuracy":  f"{metrics['accuracy']:.4f}",
        "Precision": f"{metrics['precision']:.4f}",
        "Recall":    f"{metrics['recall']:.4f}",
        "F1-score":  f"{metrics['f1']:.4f}",
        "MCC":       f"{metrics['mcc']:.4f}",
    }])
    df.to_csv(RESULT_CSV, index=False)
    print(f"Metrics saved → {RESULT_CSV}")

    
    with open(RESULT_CM, "w") as f:
        f.write("Confusion Matrix (0=non-promoter, 1=promoter):\n")
        f.write(str(cm) + "\n")
    print(f"CM saved → {RESULT_CM}")

    
    with open(RESULT_STATS, "w") as f:
        f.write(f"Total running time: {total_time:.2f} seconds\n")
        f.write(f"Peak GPU memory  : {peak_mem:.2f} MiB\n")
        if peak_mem == 0:
            f.write("(No GPU used or monitoring failed)\n")
    print(f"Stats saved → {RESULT_STATS}")


def main():
    overall_tracker = MemoryTimeTracker()

    train_dataset, val_dataset, test_dataset = prepare_data(PROMOTER_FILE, NONPROMOTER_FILE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = PromoterCNN().to(DEVICE)
    print(f"Training on {DEVICE} | train samples: {len(train_dataset):,}")

    train_model(model, train_loader, val_loader, DEVICE, tracker=overall_tracker)

    
    best_model_path = os.path.join(OUTPUT_DIR, 'best_model.pth')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        print(f"Loaded best model from {best_model_path}")
    else:
        print("Warning: best model not found, using last model.")

    metrics, cm = evaluate_model(model, test_loader, DEVICE, tracker=overall_tracker)

    total_time, peak_mem = overall_tracker.get_stats()
    save_final_results(metrics, cm, total_time, peak_mem)

    print("\nAll done.")


if __name__ == '__main__':
    main()