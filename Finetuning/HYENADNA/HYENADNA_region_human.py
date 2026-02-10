import json
import os
import time
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import Dataset, DataLoader
from standalone_hyenadna import HyenaDNAModel, CharacterTokenizer
from transformers import PreTrainedModel, PretrainedConfig
import re
from tqdm import tqdm
import torch.cuda as cuda




WEIGHTS_PATH    = "./model/HYENADNA/model/weights.ckpt"
CONFIG_PATH     = "./model/HYENADNA/model/config.json"
OUTPUT_DIR      = "./model/HYENADNA/output"
DATA_CSV        = "./data/data1/human_region.csv"
RESULT_DIR      = "./output"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_OUTPUT       = os.path.join(RESULT_DIR, "hyenadna_human_region_3class.csv")
CM_TXT_PATH      = os.path.join(RESULT_DIR, "hyenadna_human_region_cm_both.txt")
STATS_TXT_PATH   = os.path.join(RESULT_DIR, "hyenadna_human_region_stats.txt")
BEST_MODEL_PATH  = os.path.join(OUTPUT_DIR, "best_finetune_human_region.pt")




MAX_LENGTH = 2048
SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
EARLY_STOP_PATIENCE = 3
EXPECTED_CLASSES = 3
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

print(f"Device: {DEVICE}")
print(f"Output paths:")
print(f" Results CSV           : {CSV_OUTPUT}")
print(f" Confusion Matrices TXT: {CM_TXT_PATH}")
print(f" Statistics TXT        : {STATS_TXT_PATH}")
print(f" Best model            : {BEST_MODEL_PATH}\n")


torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)




df = pd.read_csv(DATA_CSV)
print("CSV columns:", df.columns.tolist())

sequences  = df['sequence'].tolist()
raw_labels = df['label'].tolist()


unique_labels = sorted(pd.Series(raw_labels).unique())
num_unique = len(unique_labels)
if num_unique != EXPECTED_CLASSES:
    print(f"警告：發現 {num_unique} 個類別，而不是預期的 {EXPECTED_CLASSES} 個")
    print("實際標籤值：", unique_labels)

label_to_id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
labels = [label_to_id[lbl] for lbl in raw_labels]

print("標籤 → 數字映射：")
for lbl, idx in label_to_id.items():
    print(f" {lbl:20} → {idx}")


train_seq, temp_seq, train_labels, temp_labels = train_test_split(
    sequences, labels, test_size=0.2, stratify=labels, random_state=SEED
)
val_seq, test_seq, val_labels, test_labels = train_test_split(
    temp_seq, temp_labels, test_size=0.5, stratify=temp_labels, random_state=SEED
)

print(f"Train: {len(train_seq):5d} | Val: {len(val_seq):5d} | Test: {len(test_seq):5d}")


tokenizer = CharacterTokenizer(
    characters=['A', 'C', 'G', 'T', 'N'],
    model_max_length=MAX_LENGTH + 2,
    add_special_tokens=False,
    padding_side='left'
)

class humanRegionDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            seq,
            truncation=True,
            max_length=self.max_length,
            padding='max_length'
        )
        input_ids = torch.tensor(encoding['input_ids'], dtype=torch.long)
        return input_ids, label

train_dataset = humanRegionDataset(train_seq, train_labels, tokenizer, MAX_LENGTH)
val_dataset   = humanRegionDataset(val_seq,   val_labels,   tokenizer, MAX_LENGTH)
test_dataset  = humanRegionDataset(test_seq,  test_labels,  tokenizer, MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)




def inject_substring(orig_str):
    modified = re.sub(r"\.mixer", ".mixer.layer", orig_str)
    modified = re.sub(r"\.mlp", ".mlp.layer", modified)
    return modified

def load_weights(scratch_dict, pretrained_dict, checkpointing=False):
    for key in scratch_dict:
        if 'backbone' in key:
            loaded_key = 'model.' + key
            if checkpointing:
                loaded_key = inject_substring(loaded_key)
            if loaded_key not in pretrained_dict:
                raise KeyError(f"Missing key in checkpoint: {loaded_key}")
            scratch_dict[key] = pretrained_dict[loaded_key]
    return scratch_dict




with open(CONFIG_PATH, 'r') as f:
    config_dict = json.load(f)

config = PretrainedConfig(**config_dict)
ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE)
pretrained_state = ckpt.get('state_dict', ckpt)
checkpointing = config_dict.get("checkpoint_mixer", False)




print("\n" + "="*60)
print("Zero-shot: frozen backbone + mean pooling + RandomForest (3-class)")
print("="*60)

zero_model = HyenaDNAModel(**config_dict, use_head=False)
zero_model.to(DEVICE)
zero_model.eval()

state_dict = load_weights(zero_model.state_dict(), pretrained_state, checkpointing=checkpointing)
zero_model.load_state_dict(state_dict)
print("Zero-shot backbone loaded.")

def extract_mean_embeddings(model, loader, device, desc="Extracting"):
    embeddings, labels_list = [], []
    with torch.no_grad():
        for input_ids, lbls in tqdm(loader, desc=desc):
            input_ids = input_ids.to(device)
            hidden = model(input_ids)
            if isinstance(hidden, (tuple, list)):
                hidden = hidden[0]
            elif isinstance(hidden, dict):
                hidden = hidden.get('last_hidden_state') or hidden.get('hidden_states', [])[-1]
            mean_emb = hidden.mean(dim=1)
            embeddings.append(mean_emb.cpu().numpy())
            labels_list.append(lbls.numpy())
    return np.concatenate(embeddings), np.concatenate(labels_list)

start_time_zero = time.time()
mem_start_zero = cuda.max_memory_allocated() / 1024**2 if DEVICE.startswith('cuda') else 0

train_emb, train_y = extract_mean_embeddings(zero_model, train_loader, DEVICE, "Train emb")
val_emb,   val_y   = extract_mean_embeddings(zero_model, val_loader,   DEVICE, "Val emb")
test_emb,  test_y  = extract_mean_embeddings(zero_model, test_loader,  DEVICE, "Test emb")

rf_clf = RandomForestClassifier(
    n_estimators=100,
    random_state=SEED,
    n_jobs=-1,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    bootstrap=True
)

rf_clf.fit(train_emb, train_y)
zero_test_pred = rf_clf.predict(test_emb)

zero_metrics = {
    "Accuracy":  accuracy_score(test_y, zero_test_pred),
    "Precision": precision_score(test_y, zero_test_pred, average='macro', zero_division=0),
    "Recall":    recall_score(test_y, zero_test_pred, average='macro', zero_division=0),
    "F1-score":  f1_score(test_y, zero_test_pred, average='macro', zero_division=0),
    "MCC":       matthews_corrcoef(test_y, zero_test_pred)
}

zero_time = time.time() - start_time_zero
zero_mem_peak = (cuda.max_memory_allocated() / 1024**2 - mem_start_zero) if DEVICE.startswith('cuda') else 0

print("\nZero-shot Test Metrics (macro avg):")
for k, v in zero_metrics.items():
    print(f" {k:10} = {v:.4f}")




print("\n" + "="*60)
print("Fine-tuning with classification head (3-class)")
print("="*60)

class HyenaForhumanRegion(PreTrainedModel):
    config_class = PretrainedConfig
    base_model_prefix = "hyenadna"

    def __init__(self, config, n_classes=EXPECTED_CLASSES):
        super().__init__(config)
        self.model = HyenaDNAModel(**config.__dict__, use_head=True, n_classes=n_classes)

    def forward(self, input_ids, labels=None):
        logits = self.model(input_ids)
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return loss, logits
        return logits

model = HyenaForhumanRegion(config)
model.to(DEVICE)

state_dict = load_weights(model.model.state_dict(), pretrained_state, checkpointing=checkpointing)
model.model.load_state_dict(state_dict)
print("Fine-tuning backbone loaded.")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

best_f1 = -float('inf')
patience_counter = 0

start_time_ft = time.time()
mem_start_ft = cuda.max_memory_allocated() / 1024**2 if DEVICE.startswith('cuda') else 0

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for input_ids, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"):
        input_ids = input_ids.to(DEVICE)
        labels    = labels.to(DEVICE)
        optimizer.zero_grad()
        loss, _ = model(input_ids, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    
    model.eval()
    val_preds, val_true = [], []
    with torch.no_grad():
        for input_ids, labels in val_loader:
            input_ids = input_ids.to(DEVICE)
            labels    = labels.to(DEVICE)
            logits = model(input_ids)
            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_true.extend(labels.cpu().numpy())

    val_f1 = f1_score(val_true, val_preds, average='macro', zero_division=0)
    print(f"Epoch {epoch:2d} | Train Loss: {avg_train_loss:.4f} | Val macro F1: {val_f1:.4f}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        patience_counter = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f" → Saved best model (macro F1={best_f1:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break


model.load_state_dict(torch.load(BEST_MODEL_PATH))
model.eval()

test_preds, test_true = [], []
with torch.no_grad():
    for input_ids, labels in test_loader:
        input_ids = input_ids.to(DEVICE)
        labels    = labels.to(DEVICE)
        logits = model(input_ids)
        preds = torch.argmax(logits, dim=1)
        test_preds.extend(preds.cpu().numpy())
        test_true.extend(labels.cpu().numpy())

ft_metrics = {
    "Accuracy":  accuracy_score(test_true, test_preds),
    "Precision": precision_score(test_true, test_preds, average='macro', zero_division=0),
    "Recall":    recall_score(test_true, test_preds, average='macro', zero_division=0),
    "F1-score":  f1_score(test_true, test_preds, average='macro', zero_division=0),
    "MCC":       matthews_corrcoef(test_true, test_preds)
}

ft_time = time.time() - start_time_ft
ft_mem_peak = (cuda.max_memory_allocated() / 1024**2 - mem_start_ft) if DEVICE.startswith('cuda') else 0

print("\nFine-tuning Test Metrics (macro avg):")
for k, v in ft_metrics.items():
    print(f" {k:10} = {v:.4f}")






rows = []
for method, metrics in [("Zero-shot", zero_metrics), ("Fine-tune", ft_metrics)]:
    row = {"Method": method}
    row.update({k: f"{v:.4f}" for k, v in metrics.items()})
    rows.append(row)

pd.DataFrame(rows).to_csv(CSV_OUTPUT, index=False)
print(f"\nResults saved → {CSV_OUTPUT}")


cm_zero = confusion_matrix(test_y, zero_test_pred)
cm_ft   = confusion_matrix(test_true, test_preds)

with open(CM_TXT_PATH, 'w', encoding='utf-8') as f:
    f.write("HyenaDNA - human Region Classification (3-class)\n")
    f.write("Confusion Matrices - Zero-shot vs Fine-tune\n")
    f.write("=" * 80 + "\n\n")

    
    f.write("1. Zero-shot (frozen backbone + mean pool + RandomForest)\n")
    f.write("-" * 70 + "\n")
    f.write("True \\ Predicted | " + " | ".join(f"{lbl:>12}" for lbl in unique_labels) + "\n")
    f.write("-" * 70 + "\n")
    for i, true_lbl in enumerate(unique_labels):
        row = [f"{true_lbl:>12}"] + [f"{cm_zero[i,j]:12d}" for j in range(len(unique_labels))]
        f.write(" | ".join(row) + "\n")
    f.write("\n")
    f.write(f"Total samples: {len(test_y)}\n")
    f.write(f"Accuracy: {zero_metrics['Accuracy']:.4f}\n\n")

    f.write("=" * 80 + "\n\n")

    
    f.write("2. Fine-tune (full model training)\n")
    f.write("-" * 70 + "\n")
    f.write("True \\ Predicted | " + " | ".join(f"{lbl:>12}" for lbl in unique_labels) + "\n")
    f.write("-" * 70 + "\n")
    for i, true_lbl in enumerate(unique_labels):
        row = [f"{true_lbl:>12}"] + [f"{cm_ft[i,j]:12d}" for j in range(len(unique_labels))]
        f.write(" | ".join(row) + "\n")
    f.write("\n")
    f.write(f"Total samples: {len(test_true)}\n")
    f.write(f"Accuracy: {ft_metrics['Accuracy']:.4f}\n\n")

print(f"Confusion matrices (both) saved → {CM_TXT_PATH}")


stats_content = f
with open(STATS_TXT_PATH, 'w', encoding='utf-8') as f:
    f.write(stats_content)

print(f"Statistics saved → {STATS_TXT_PATH}")
print("\nAll done.")