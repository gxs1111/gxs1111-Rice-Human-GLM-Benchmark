import os
import time
import random
import torch
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    TrainerCallback
)
from torch.utils.data import Dataset as TorchDataset
from datasets import Dataset as HFDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm


CSV_PATH = "./data/data1/human_region.csv"
MODEL_PATH = "./model/NTV2/model"
OUTPUT_DIR = "./model/NTV2/output_region_3class"
RESULT_DIR = "./output"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RESULT_CSV    = os.path.join(RESULT_DIR, "ntv2_human_region_3class.csv")
RESULT_CM     = os.path.join(RESULT_DIR, "ntv2_human_region_cm.txt")
RESULT_STATS  = os.path.join(RESULT_DIR, "ntv2_human_region_stats.txt")
RESULT_REPORT = os.path.join(RESULT_DIR, "ntv2_human_region_report.txt")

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



def load_human_region_data(csv_path: str) -> Tuple[List[str], List[int], Dict[int, str]]:
    df = pd.read_csv(csv_path)
    sequences = df['sequence'].astype(str).str.upper().str.strip().tolist()

    label_unique = sorted(df['label'].unique())
    print("Detected labels:", label_unique)
    if len(label_unique) != 3:
        print(f"[WARNING] Found {len(label_unique)} unique labels, expected 3")

    label_to_id = {lbl: idx for idx, lbl in enumerate(label_unique)}
    id_to_label = {v: k for k, v in label_to_id.items()}

    labels = [label_to_id[lbl] for lbl in df['label']]

    print(f"Total samples: {len(sequences)}")
    print("Class distribution:")
    print(pd.Series(labels).value_counts().sort_index().to_string())

    return sequences, labels, id_to_label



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
        return {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "labels": self.labels[idx]
        }



def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    average = 'macro'
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average=average, zero_division=0),
        "recall": recall_score(labels, predictions, average=average, zero_division=0),
        "f1": f1_score(labels, predictions, average=average, zero_division=0),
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
                print(f"Early stopping triggered after {self.epochs_no_improve} epochs without improvement")
                control.should_training_stop = True



def save_results(finetune_metrics, finetune_cm, train_time, peak_mem, id_to_label, report_str):
    data = [{
        "Model": "NTV2",
        "Setting": "Fine-tuned",
        **{k: f"{v:.4f}" for k, v in finetune_metrics.items()}
    }]

    pd.DataFrame(data).to_csv(RESULT_CSV, index=False)
    print(f"Results saved → {RESULT_CSV}")

    with open(RESULT_CM, "w") as f:
        f.write("Confusion Matrix (rows=true, cols=pred):\n")
        f.write("Label mapping: " + str(id_to_label) + "\n\n")
        f.write("Fine-tuned:\n" + str(finetune_cm) + "\n")
    print(f"CM saved → {RESULT_CM}")

    with open(RESULT_REPORT, "w") as f:
        f.write("Fine-tuned classification report (test set):\n")
        f.write(report_str)
    print(f"Report saved → {RESULT_REPORT}")

    with open(RESULT_STATS, "w") as f:
        f.write(f"Training time: {train_time:.2f} seconds\n")
        f.write(f"Peak GPU memory: {peak_mem:.2f} MiB\n")
    print(f"Stats saved → {RESULT_STATS}")



def main():
    set_all_seeds()

    print("Loading human region data...")
    sequences, labels, id_to_label = load_human_region_data(CSV_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print("Computing max token length (sampled)...")
    token_lengths = []
    sample_ratio = max(1, len(sequences) // 500)
    for seq in tqdm(sequences[::sample_ratio]):
        tokens = tokenizer(seq, add_special_tokens=True, truncation=False, return_tensors="pt")
        token_lengths.append(tokens["input_ids"].shape[1])

    MAX_LENGTH = min(max(token_lengths), 4096)
    print(f"Max token length (capped): {MAX_LENGTH}")

    
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=SEED
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5,
        stratify=[labels[i] for i in temp_idx],
        random_state=SEED
    )

    train_seqs = [sequences[i] for i in train_idx]
    val_seqs   = [sequences[i] for i in val_idx]
    test_seqs  = [sequences[i] for i in test_idx]

    train_lbls = [labels[i] for i in train_idx]
    val_lbls   = [labels[i] for i in val_idx]
    test_lbls  = [labels[i] for i in test_idx]

    print(f"Train: {len(train_idx):4d} | Val: {len(val_idx):4d} | Test: {len(test_idx):4d}")

    
    train_ds = NTV2Dataset(train_seqs, train_lbls, tokenizer, MAX_LENGTH)
    val_ds   = NTV2Dataset(val_seqs,   val_lbls,   tokenizer, MAX_LENGTH)
    test_ds  = NTV2Dataset(test_seqs,  test_lbls,  tokenizer, MAX_LENGTH)

    
    train_hf = HFDataset.from_dict({
        "input_ids": [train_ds[i]["input_ids"] for i in range(len(train_ds))],
        "attention_mask": [train_ds[i]["attention_mask"] for i in range(len(train_ds))],
        "labels": train_lbls
    })
    val_hf = HFDataset.from_dict({
        "input_ids": [val_ds[i]["input_ids"] for i in range(len(val_ds))],
        "attention_mask": [val_ds[i]["attention_mask"] for i in range(len(val_ds))],
        "labels": val_lbls
    })
    test_hf = HFDataset.from_dict({
        "input_ids": [test_ds[i]["input_ids"] for i in range(len(test_ds))],
        "attention_mask": [test_ds[i]["attention_mask"] for i in range(len(test_ds))],
        "labels": test_lbls
    })

    num_classes = len(id_to_label)
    print(f"→ Performing {num_classes}-class classification")

    
    print("\n=== Fine-tuning ===")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=num_classes,
        trust_remote_code=True,
        problem_type="single_label_classification"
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
    update_mem()

    
    test_results = trainer.evaluate(test_hf)
    finetune_metrics = {
        k.replace("eval_", ""): v
        for k, v in test_results.items()
        if k.startswith("eval_") and k not in ["eval_runtime", "eval_samples_per_second", "eval_steps_per_second"]
    }

    predictions = trainer.predict(test_hf).predictions
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = np.array(test_lbls)
    finetune_cm = confusion_matrix(true_labels, pred_labels)

    
    target_names = [id_to_label[i] for i in range(num_classes)]
    report_str = classification_report(
        true_labels, pred_labels,
        target_names=target_names,
        digits=4, zero_division=0
    )
    print("\n" + "=" * 50)
    print("Fine-tuned Test Set Performance:")
    print(report_str)

    train_time = time.time() - start_time

    save_results(
        finetune_metrics, finetune_cm,
        train_time, peak_mem, id_to_label, report_str
    )

    trainer.save_model(os.path.join(OUTPUT_DIR, "best_model"))
    print("Training completed!")


if __name__ == "__main__":
    main()