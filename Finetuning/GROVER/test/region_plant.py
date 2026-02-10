import os
import time
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from collections import Counter


DATA_CSV = "./data/data1/plant_region.csv"
MODEL_PATH = "./model/GROVER/model"  # 请替换成实际GROVER模型路径
OUTPUT_DIR = "./model/GROVER/output_3class"
RESULT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RESULT_CSV = os.path.join(RESULT_DIR, "grover_plant_region_3class.csv")
RESULT_CM = os.path.join(RESULT_DIR, "grover_plant_region_3class_cm.txt")
RESULT_STATS = os.path.join(RESULT_DIR, "grover_plant_region_3class_stats.txt")

SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
PATIENCE = 3
MAX_LENGTH = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] All seeds fixed to {seed}")



def load_and_prepare_data(csv_path: str) -> Tuple[List[str], List[int], Dict[str, int]]:
    df = pd.read_csv(csv_path)
    sequences = df['sequence'].astype(str).str.upper().tolist()
    raw_labels = df['label'].astype(str).tolist()

    label_counter = Counter(raw_labels)
    top_labels = [lbl for lbl, _ in label_counter.most_common(3)]
    print("Detected top labels (up to 3):", top_labels)
    print("Original label distribution:", dict(label_counter))

    label_map = {lbl: idx for idx, lbl in enumerate(top_labels)}
    print("Label mapping:", label_map)

    final_sequences = []
    final_labels = []
    for seq, lbl in zip(sequences, raw_labels):
        if lbl in label_map:
            final_sequences.append(seq)
            final_labels.append(label_map[lbl])

    print(f"After filtering to top-3 labels: {len(final_sequences)} samples remain")
    print("Final class distribution:", Counter(final_labels))

    return final_sequences, final_labels, label_map



class GroverDataset(Dataset):
    def __init__(self, sequences: List[str], labels: List[int], tokenizer, max_length: int):
        self.sequences = sequences
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        tokenized = self.tokenizer(
            seq,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "labels": self.labels[idx]
        }



def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    pred_labels = np.argmax(preds, axis=1)
    return {
        "accuracy": accuracy_score(labels, pred_labels),
        "precision": precision_score(labels, pred_labels, average="macro", zero_division=0),
        "recall": recall_score(labels, pred_labels, average="macro", zero_division=0),
        "f1": f1_score(labels, pred_labels, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(labels, pred_labels),
    }


class MemoryTimeTracker:
    def __init__(self):
        self.start_time = time.time()
        self.peak_mem_mib = 0

    def update_mem(self):
        if torch.cuda.is_available():
            current = torch.cuda.max_memory_allocated() / (1024 ** 2)
            self.peak_mem_mib = max(self.peak_mem_mib, current)

    def get_stats(self):
        total_time = time.time() - self.start_time
        return total_time, self.peak_mem_mib



def train_epoch(model, loader, optimizer, criterion, device, epoch, tracker):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc=f"Train Epoch {epoch}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        tracker.update_mem()

    return total_loss / len(loader)


def eval_epoch(model, loader, criterion, device, split="Val"):
    model.eval()
    total_loss = 0
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            total_loss += loss.item()

            all_logits.append(outputs.logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    total_loss /= len(loader)
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    metrics = compute_metrics(logits, labels)

    return total_loss, metrics


def save_results(finetune_metrics, finetune_cm, train_time, peak_mem):
    data = [{
        "Model": "GROVER",
        "Setting": "Fine-tuned",
        "Accuracy": f"{finetune_metrics['accuracy']:.4f}",
        "Precision(macro)": f"{finetune_metrics['precision']:.4f}",
        "Recall(macro)": f"{finetune_metrics['recall']:.4f}",
        "F1(macro)": f"{finetune_metrics['f1']:.4f}",
        "MCC": f"{finetune_metrics['mcc']:.4f}",
    }]

    pd.DataFrame(data).to_csv(RESULT_CSV, index=False)
    print(f"Results saved to {RESULT_CSV}")

    with open(RESULT_CM, "w") as f:
        f.write("Confusion Matrix (rows=true, cols=pred):\n")
        f.write("Fine-tuned:\n" + str(finetune_cm) + "\n")
    print(f"CM saved to {RESULT_CM}")

    with open(RESULT_STATS, "w") as f:
        f.write(f"Training time: {train_time:.2f} seconds\n")
        f.write(f"Peak GPU memory: {peak_mem:.2f} MiB\n")
    print(f"Stats saved to {RESULT_STATS}")



def main():
    set_all_seeds()
    print("Loading data...")
    all_sequences, all_labels, label_map = load_and_prepare_data(DATA_CSV)
    num_classes = len(label_map)
    print(f"Number of classes for this task: {num_classes}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, use_fast=True
    )
    print(f"Using fixed max_length = {MAX_LENGTH}")

    
    indices = np.arange(len(all_labels))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, stratify=all_labels, random_state=SEED
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5,
        stratify=[all_labels[i] for i in temp_idx],
        random_state=SEED
    )

    train_seqs = [all_sequences[i] for i in train_idx]
    val_seqs   = [all_sequences[i] for i in val_idx]
    test_seqs  = [all_sequences[i] for i in test_idx]

    train_lbls = [all_labels[i] for i in train_idx]
    val_lbls   = [all_labels[i] for i in val_idx]
    test_lbls  = [all_labels[i] for i in test_idx]

    train_ds = GroverDataset(train_seqs, train_lbls, tokenizer, MAX_LENGTH)
    val_ds   = GroverDataset(val_seqs,   val_lbls,   tokenizer, MAX_LENGTH)
    test_ds  = GroverDataset(test_seqs,  test_lbls,  tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    
    print("\n=== Fine-tuning ===")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=num_classes,
        trust_remote_code=True
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    tracker = MemoryTimeTracker()
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    early_stop_counter = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch, tracker)
        val_loss, val_metrics = eval_epoch(model, val_loader, criterion, DEVICE, "Val")

        print(f"Epoch {epoch:2d} | Val loss: {val_loss:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f} | F1(macro): {val_metrics['f1']:.4f} | MCC: {val_metrics['mcc']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= PATIENCE:
                print("Early stopping triggered")
                break

        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            model.save_pretrained(os.path.join(OUTPUT_DIR, "best_model"))
            tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "best_model"))
            print(f" → Saved better model (val F1 = {best_val_f1:.4f})")

    
    print("\n=== Final evaluation on test set (fine-tuned) ===")
    _, finetune_metrics = eval_epoch(model, test_loader, criterion, DEVICE, "Test")
    print("Fine-tuned test metrics:")
    for k, v in finetune_metrics.items():
        print(f" {k:12}: {v:.4f}")

    
    model.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Computing CM"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_true.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_true = np.concatenate(all_true)
    finetune_cm = confusion_matrix(all_true, all_preds)

    
    train_time, peak_mem = tracker.get_stats()
    save_results(finetune_metrics, finetune_cm, train_time, peak_mem)

    print("\nAll done!")


if __name__ == "__main__":
    main()