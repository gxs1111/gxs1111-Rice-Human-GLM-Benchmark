import os
import time
import random
import torch
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from torch.utils.data import DataLoader, Dataset as TorchDataset
from datasets import Dataset as HFDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm


MODEL_PATH = "./model/AGRONT/model"
CSV_PATH = "./data/data1/human_species.csv"
OUTPUT_DIR = "./model/AGRONT/output"
RESULT_DIR = "./benchmark/output"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RESULT_CSV = os.path.join(RESULT_DIR, "agront_species5_human.csv")
RESULT_CM = os.path.join(RESULT_DIR, "agront_species5_human_cm.txt")
RESULT_STATS = os.path.join(RESULT_DIR, "agront_species5_human_stats.txt")

SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
EARLY_STOP_PATIENCE = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] 随机种子固定为 {seed}")


def load_csv_data(csv_path: str) -> Tuple[List[str], List[int], List[str]]:
    df = pd.read_csv(csv_path)
    if 'sequence' not in df.columns or 'species' not in df.columns:
        raise ValueError("CSV 必须包含 'sequence' 和 'species' 两列")

    sequences = df['sequence'].astype(str).str.upper().tolist()
    raw_species = df['species'].astype(str).tolist()

    unique_species = sorted(set(raw_species))
    if len(unique_species) != 5:
        print(f"[WARNING] 检测到 {len(unique_species)} 个物种（期望 5 个）：{unique_species}")

    species_to_id = {sp: idx for idx, sp in enumerate(unique_species)}
    labels = [species_to_id[sp] for sp in raw_species]

    print(f"总样本数: {len(sequences)}")
    print("检测到的物种（按字母排序）及其映射：")
    for idx, sp in enumerate(unique_species):
        count = raw_species.count(sp)
        print(f"  {idx} → '{sp}' (样本数: {count})")

    return sequences, labels, unique_species


class AGRONTDataset(TorchDataset):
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
            add_special_tokens=False,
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


@torch.no_grad()
def extract_embeddings(
    model,
    dataset: AGRONTDataset,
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

    print(f"[{subset_name.upper()}] 提取 embedding | 样本数: {len(dataset):,} | max_len: {dataset.max_length}")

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

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    embeddings = np.concatenate(embeddings, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)
    print(f"[{subset_name.upper()}] 完成 → embedding shape: {embeddings.shape}")
    return embeddings, labels_all


def zero_shot_rf(train_emb: np.ndarray, train_lbl: np.ndarray,
                 test_emb: np.ndarray, test_lbl: np.ndarray) -> Tuple[Dict, np.ndarray]:
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        bootstrap=True
    )
    print("训练 Random Forest (zero-shot)...")
    clf.fit(train_emb, train_lbl)
    preds = clf.predict(test_emb)

    metrics = {
        "accuracy": accuracy_score(test_lbl, preds),
        "precision_macro": precision_score(test_lbl, preds, average='macro', zero_division=0),
        "recall_macro": recall_score(test_lbl, preds, average='macro', zero_division=0),
        "f1_macro": f1_score(test_lbl, preds, average='macro', zero_division=0),
        "mcc": matthews_corrcoef(test_lbl, preds),
    }
    cm = confusion_matrix(test_lbl, preds)
    return metrics, cm


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_macro": precision_score(labels, preds, average='macro', zero_division=0),
        "recall_macro": recall_score(labels, preds, average='macro', zero_division=0),
        "f1_macro": f1_score(labels, preds, average='macro', zero_division=0),
        "mcc": matthews_corrcoef(labels, preds),
    }


def save_benchmark_results(zero_metrics, finetune_metrics, zero_cm, finetune_cm, train_time, peak_mem, species_names):
    data = [
        {
            "Model": "AGRONT",
            "Setting": "Zero-shot (mean-pool + RF)",
            "Accuracy": f"{zero_metrics['accuracy']:.4f}",
            "Precision_macro": f"{zero_metrics['precision_macro']:.4f}",
            "Recall_macro": f"{zero_metrics['recall_macro']:.4f}",
            "F1_macro": f"{zero_metrics['f1_macro']:.4f}",
            "MCC": f"{zero_metrics['mcc']:.4f}",
        },
        {
            "Model": "AGRONT",
            "Setting": "Fine-tuned",
            "Accuracy": f"{finetune_metrics.get('eval_accuracy', 0):.4f}",
            "Precision_macro": f"{finetune_metrics.get('eval_precision_macro', 0):.4f}",
            "Recall_macro": f"{finetune_metrics.get('eval_recall_macro', 0):.4f}",
            "F1_macro": f"{finetune_metrics.get('eval_f1_macro', 0):.4f}",
            "MCC": f"{finetune_metrics.get('eval_mcc', 0):.4f}",
        }
    ]
    pd.DataFrame(data).to_csv(RESULT_CSV, index=False)
    print(f"性能表格保存至: {RESULT_CSV}")

    with open(RESULT_CM, "w", encoding="utf-8") as f:
        f.write("物种对应（0~4）：\n")
        for i, sp in enumerate(species_names):
            f.write(f"{i} = {sp}\n")
        f.write("\nZero-shot 混淆矩阵:\n" + str(zero_cm) + "\n\n")
        f.write("Fine-tuned 混淆矩阵:\n" + str(finetune_cm) + "\n")
    print(f"混淆矩阵保存至: {RESULT_CM}")

    with open(RESULT_STATS, "w", encoding="utf-8") as f:
        f.write(f"Fine-tuning 总时间: {train_time:.2f} 秒\n")
        f.write(f"峰值 GPU 显存: {peak_mem:.2f} MiB\n")
    print(f"统计信息保存至: {RESULT_STATS}")


def main():
    set_all_seeds()

    print("加载 CSV 数据...")
    all_seqs, all_lbls, species_names = load_csv_data(CSV_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        add_special_tokens=False
    )
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    print("计算最大 token 长度...")
    max_len = 0
    for seq in tqdm(all_seqs, desc="Token length"):
        tokens = tokenizer(seq, add_special_tokens=False, truncation=False, return_tensors="pt")
        max_len = max(max_len, tokens["input_ids"].shape[1])
    MAX_LENGTH = max_len + 16
    print(f"动态 max_length = {MAX_LENGTH}")

    indices = np.arange(len(all_lbls))
    train_idx, temp_idx = train_test_split(indices, test_size=0.2, stratify=all_lbls, random_state=SEED)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[all_lbls[i] for i in temp_idx], random_state=SEED)
    print(f"划分 → train:{len(train_idx)} | val:{len(val_idx)} | test:{len(test_idx)}")

    train_seqs = [all_seqs[i] for i in train_idx]
    val_seqs   = [all_seqs[i] for i in val_idx]
    test_seqs  = [all_seqs[i] for i in test_idx]
    train_lbls = [all_lbls[i] for i in train_idx]
    val_lbls   = [all_lbls[i] for i in val_idx]
    test_lbls  = [all_lbls[i] for i in test_idx]

    train_ds = AGRONTDataset(train_seqs, train_lbls, tokenizer, MAX_LENGTH)
    val_ds   = AGRONTDataset(val_seqs,   val_lbls,   tokenizer, MAX_LENGTH)
    test_ds  = AGRONTDataset(test_seqs,  test_lbls,  tokenizer, MAX_LENGTH)

    
    print("\n" + "="*70)
    print("Zero-shot 阶段开始")
    model_emb = AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        output_hidden_states=True,
        ignore_mismatched_sizes=True
    ).to(DEVICE)
    model_emb.resize_token_embeddings(len(tokenizer))

    train_emb, train_lbl_np = extract_embeddings(model_emb, train_ds, DEVICE, subset_name="TRAIN")
    val_emb,   val_lbl_np   = extract_embeddings(model_emb, val_ds,   DEVICE, subset_name="VAL")
    test_emb,  test_lbl_np  = extract_embeddings(model_emb, test_ds,  DEVICE, subset_name="TEST")

    zero_metrics, zero_cm = zero_shot_rf(train_emb, train_lbl_np, test_emb, test_lbl_np)
    print("\nZero-shot 结果:")
    for k, v in zero_metrics.items():
        print(f"  {k:<10}: {v:.4f}")

    del model_emb
    torch.cuda.empty_cache()

    
    print("\n" + "="*70)
    print("Fine-tuning 阶段开始 (5分类)")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=5,
        trust_remote_code=True,
        ignore_mismatched_sizes=True
    ).to(DEVICE)
    model.resize_token_embeddings(len(tokenizer))

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
        learning_rate=LEARNING_RATE,
        warmup_steps=0,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",  # 修复 KeyError：用 f1_macro
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=HFDataset.from_dict({
            "input_ids": [train_ds[i]["input_ids"] for i in range(len(train_ds))],
            "attention_mask": [train_ds[i]["attention_mask"] for i in range(len(train_ds))],
            "labels": train_lbls
        }),
        eval_dataset=HFDataset.from_dict({
            "input_ids": [val_ds[i]["input_ids"] for i in range(len(val_ds))],
            "attention_mask": [val_ds[i]["attention_mask"] for i in range(len(val_ds))],
            "labels": val_lbls
        }),
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOP_PATIENCE,
                early_stopping_threshold=0.001
            )
        ]
    )

    start_time = time.time()
    peak_mem = 0.0

    def update_peak():
        nonlocal peak_mem
        if torch.cuda.is_available():
            curr = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_mem = max(peak_mem, curr)

    update_peak()
    trainer.train()
    update_peak()

    test_hf = HFDataset.from_dict({
        "input_ids": [test_ds[i]["input_ids"] for i in range(len(test_ds))],
        "attention_mask": [test_ds[i]["attention_mask"] for i in range(len(test_ds))],
        "labels": test_lbls
    })
    test_results = trainer.evaluate(test_hf)
    finetune_metrics = test_results

    preds = trainer.predict(test_hf).predictions
    finetune_cm = confusion_matrix(test_lbl_np, np.argmax(preds, axis=1))

    train_time = time.time() - start_time
    save_benchmark_results(zero_metrics, finetune_metrics, zero_cm, finetune_cm, train_time, peak_mem, species_names)

    trainer.save_model(os.path.join(OUTPUT_DIR, "best_model"))
    print("\n全部完成。结果保存在:", RESULT_DIR)

if __name__ == "__main__":
    main()