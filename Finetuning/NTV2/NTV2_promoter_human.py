import os
import time
import random
import torch
import numpy as np
import pandas as pd
from typing import List, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, TrainerCallback
from torch.utils.data import DataLoader, Dataset as TorchDataset
from datasets import Dataset as HFDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from Bio import SeqIO


FASTA_POSITIVE = "./data/data1/human_promoter_20000.fasta"
FASTA_NEGATIVE = "./data/data1/human_nonpromoter_20000.fasta"
MODEL_PATH = "./model/NTV2/model"
OUTPUT_DIR = "./model/NTV2/output/promoter"
RESULT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RESULT_CSV = os.path.join(RESULT_DIR, "ntv2_promoter_human.csv")
RESULT_CM = os.path.join(RESULT_DIR, "ntv2_promoter_human_cm.txt")
RESULT_STATS = os.path.join(RESULT_DIR, "ntv2_promoter_human_stats.txt")

SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] All seeds fixed to {seed}")


def load_fasta(fasta_path: str, label: int) -> Tuple[List[str], List[int]]:
    sequences = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq).upper()
        sequences.append(seq)
    labels = [label] * len(sequences)
    return sequences, labels


class NTV2Dataset(TorchDataset):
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
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": self.labels[idx]
        }


@torch.no_grad()
def extract_embeddings(
    model,
    dataset: TorchDataset,
    device,
    batch_size: int = BATCH_SIZE,
    subset_name: str = "subset"
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    embeddings = []
    labels_all = []

    print(f"[{subset_name}] Extracting embeddings | samples: {len(dataset):,} ")

    for batch in tqdm(loader, desc=f"Extract {subset_name}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        lbl = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-1]
        masked = hidden_states * attention_mask.unsqueeze(-1)
        sum_h = masked.sum(dim=1)
        count = attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        pooled = sum_h / count

        embeddings.append(pooled.cpu().numpy())
        labels_all.append(lbl.cpu().numpy())

        torch.cuda.empty_cache()

    embeddings = np.concatenate(embeddings, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)
    print(f"[{subset_name}] Done → emb shape: {embeddings.shape}")
    return embeddings, labels_all


def zero_shot_rf(train_emb: np.ndarray, train_lbl: np.ndarray,
                 test_emb: np.ndarray, test_lbl: np.ndarray) -> Tuple[dict, np.ndarray]:
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        bootstrap=True
    )
    print("Training Random Forest (zero-shot)...")
    clf.fit(train_emb, train_lbl)
    preds = clf.predict(test_emb)

    metrics = {
        "accuracy": accuracy_score(test_lbl, preds),
        "recall": recall_score(test_lbl, preds, zero_division=0),
        "precision": precision_score(test_lbl, preds, zero_division=0),
        "f1": f1_score(test_lbl, preds, zero_division=0),
        "mcc": matthews_corrcoef(test_lbl, preds),
    }
    cm = confusion_matrix(test_lbl, preds)
    return metrics, cm


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "precision": precision_score(labels, predictions, zero_division=0),
        "mcc": matthews_corrcoef(labels, predictions),
    }

class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience=3):
        self.patience = patience
        self.best_f1 = -float("inf")
        self.epochs_no_improve = 0

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        current_f1 = metrics.get("eval_f1", -float("inf"))
        if current_f1 > self.best_f1:
            self.best_f1 = current_f1
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                print(f"Early stopping triggered: no improvement in validation F1 for {self.patience} epochs")
                control.should_training_stop = True


def save_results(zero_metrics, finetune_metrics, zero_cm, finetune_cm, train_time, peak_mem):
    data = [
        {
            "Model": "NTV2",
            "Setting": "Zero-shot (mean-pool + RF)",
            "Accuracy": f"{zero_metrics['accuracy']:.4f}",
            "Recall": f"{zero_metrics['recall']:.4f}",
            "Precision": f"{zero_metrics['precision']:.4f}",
            "F1-score": f"{zero_metrics['f1']:.4f}",
            "MCC": f"{zero_metrics['mcc']:.4f}",
        },
        {
            "Model": "NTV2",
            "Setting": "Fine-tuned",
            "Accuracy": f"{finetune_metrics['accuracy']:.4f}",
            "Recall": f"{finetune_metrics['recall']:.4f}",
            "Precision": f"{finetune_metrics['precision']:.4f}",
            "F1-score": f"{finetune_metrics['f1']:.4f}",
            "MCC": f"{finetune_metrics['mcc']:.4f}",
        }
    ]
    pd.DataFrame(data).to_csv(RESULT_CSV, index=False)
    print(f"Results saved to {RESULT_CSV}")

    with open(RESULT_CM, "w") as f:
        f.write("Confusion Matrix (0=negative, 1=positive promoter):\n")
        f.write("Zero-shot:\n" + str(zero_cm) + "\n\n")
        f.write("Fine-tuned:\n" + str(finetune_cm) + "\n")
    print(f"CM saved to {RESULT_CM}")

    with open(RESULT_STATS, "w") as f:
        f.write(f"Training time: {train_time:.2f} seconds\n")
        f.write(f"Peak GPU memory: {peak_mem:.2f} MiB\n")
    print(f"Stats saved to {RESULT_STATS}")


def main():
    set_all_seeds()

    print("Loading sequences...")
    pos_seqs, pos_lbls = load_fasta(FASTA_POSITIVE, 1)
    neg_seqs, neg_lbls = load_fasta(FASTA_NEGATIVE, 0)
    all_sequences = pos_seqs + neg_seqs
    all_labels = pos_lbls + neg_lbls
    print(f"Total samples: {len(all_sequences)} (positive: {sum(all_labels)}, negative: {len(all_labels) - sum(all_labels)})")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print("Computing max token length...")
    token_lengths = []
    for seq in tqdm(all_sequences):
        tokens = tokenizer(seq, add_special_tokens=True, truncation=False, return_tensors="pt")
        token_lengths.append(tokens["input_ids"].shape[1])
    MAX_LENGTH = max(token_lengths)
    print(f"Max token length: {MAX_LENGTH}")

    
    indices = np.arange(len(all_labels))
    train_idx, temp_idx = train_test_split(indices, test_size=0.2, stratify=all_labels, random_state=SEED)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[all_labels[i] for i in temp_idx], random_state=SEED)
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    train_seqs = [all_sequences[i] for i in train_idx]
    val_seqs = [all_sequences[i] for i in val_idx]
    test_seqs = [all_sequences[i] for i in test_idx]
    train_lbls = [all_labels[i] for i in train_idx]
    val_lbls = [all_labels[i] for i in val_idx]
    test_lbls = [all_labels[i] for i in test_idx]

    
    train_ds_custom = NTV2Dataset(train_seqs, train_lbls, tokenizer, MAX_LENGTH)
    val_ds_custom   = NTV2Dataset(val_seqs,   val_lbls,   tokenizer, MAX_LENGTH)
    test_ds_custom  = NTV2Dataset(test_seqs,  test_lbls,  tokenizer, MAX_LENGTH)

    
    train_hf = HFDataset.from_dict({
        "input_ids": [train_ds_custom[i]["input_ids"] for i in range(len(train_ds_custom))],
        "attention_mask": [train_ds_custom[i]["attention_mask"] for i in range(len(train_ds_custom))],
        "labels": train_lbls
    })
    val_hf = HFDataset.from_dict({
        "input_ids": [val_ds_custom[i]["input_ids"] for i in range(len(val_ds_custom))],
        "attention_mask": [val_ds_custom[i]["attention_mask"] for i in range(len(val_ds_custom))],
        "labels": val_lbls
    })
    test_hf = HFDataset.from_dict({
        "input_ids": [test_ds_custom[i]["input_ids"] for i in range(len(test_ds_custom))],
        "attention_mask": [test_ds_custom[i]["attention_mask"] for i in range(len(test_ds_custom))],
        "labels": test_lbls
    })

    
    print("=== Zero-shot ===")
    model_emb = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, num_labels=2, output_hidden_states=True, trust_remote_code=True
    ).to(DEVICE)

    train_emb, train_lbl_arr = extract_embeddings(model_emb, train_ds_custom, DEVICE, subset_name="TRAIN")
    val_emb,   val_lbl_arr   = extract_embeddings(model_emb, val_ds_custom,   DEVICE, subset_name="VAL")
    test_emb,  test_lbl_arr  = extract_embeddings(model_emb, test_ds_custom,  DEVICE, subset_name="TEST")

    zero_metrics, zero_cm = zero_shot_rf(train_emb, train_lbl_arr, test_emb, test_lbl_arr)
    print("Zero-shot metrics:")
    for k, v in zero_metrics.items():
        print(f"  {k} : {v:.4f}")

    del model_emb
    torch.cuda.empty_cache()

    
    print("=== Fine-tuning ===")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, num_labels=2, trust_remote_code=True
    ).to(DEVICE)

    start_time = time.time()
    peak_mem = 0

    def update_mem():
        nonlocal peak_mem
        if torch.cuda.is_available():
            current = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_mem = max(peak_mem, current)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=0,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=val_hf,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(patience=EARLY_STOPPING_PATIENCE)]
    )

    trainer.train()

    
    test_results = trainer.evaluate(test_hf)
    finetune_metrics = {
        "accuracy": test_results.get("eval_accuracy", 0),
        "recall": test_results.get("eval_recall", 0),
        "precision": test_results.get("eval_precision", 0),
        "f1": test_results.get("eval_f1", 0),
        "mcc": test_results.get("eval_mcc", 0),
    }

    
    predictions = trainer.predict(test_hf).predictions
    finetune_cm = confusion_matrix(test_lbl_arr, np.argmax(predictions, axis=1))

    train_time = time.time() - start_time
    update_mem()

    save_results(zero_metrics, finetune_metrics, zero_cm, finetune_cm, train_time, peak_mem)

    trainer.save_model(os.path.join(OUTPUT_DIR, "best_model"))
    print("Training completed!")

if __name__ == "__main__":
    main()