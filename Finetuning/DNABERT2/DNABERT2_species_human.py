import os
import time
import random
from typing import List, Tuple, Dict
import torch
import numpy as np
import pandas as pd
import transformers
from torch.utils.data import Dataset, DataLoader
from transformers import EarlyStoppingCallback, TrainerCallback, TrainingArguments, Trainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from typing import List, Optional, Any, Dict, Tuple

MODEL_PATH = "./model/DNABERT2/model"
CSV_PATH = "./data/data1/human_species.csv"
OUTPUT_DIR = "./model/DNABERT2/output_species5"
RESULT_DIR = "./output"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RESULT_CSV = os.path.join(RESULT_DIR, "dnabert2_human_species5.csv")
RESULT_CM = os.path.join(RESULT_DIR, "dnabert2_human_species5_cm.txt")
RESULT_STATS = os.path.join(RESULT_DIR, "dnabert2_human_species5_stats.txt")

NUM_EPOCHS = 20
LEARNING_RATE = 2e-5
PER_DEVICE_TRAIN_BATCH_SIZE = 16
PER_DEVICE_EVAL_BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 1
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_THRESHOLD = 0.001
SEED = 42

def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    transformers.set_seed(seed)
    print(f"[INFO] 所有随机种子已固定为 {seed}")


def load_csv_data(csv_path: str) -> Tuple[List[str], List[int], List[str]]:
    df = pd.read_csv(csv_path)
    if 'sequence' not in df.columns or 'species' not in df.columns:
        raise ValueError("CSV 必须包含 'sequence' 和 'species' 两列")
    sequences = df['sequence'].astype(str).str.upper().tolist()
    species_list = df['species'].astype(str).tolist()
    unique_species = sorted(set(species_list))
    if len(unique_species) != 5:
        print(f"[WARNING] 检测到 {len(unique_species)} 个物种（期望5个）：{unique_species}")
    species_to_label = {sp: idx for idx, sp in enumerate(unique_species)}
    labels = [species_to_label[sp] for sp in species_list]
    print(f"总样本数: {len(sequences)}")
    print("检测到的5个物种（按字母排序）及其标签：")
    for idx, sp in enumerate(unique_species):
        count = species_list.count(sp)
        print(f" {idx} → {sp} (样本数: {count})")
    return sequences, labels, unique_species


class humanSpeciesDataset(Dataset):
    def __init__(self, sequences: List[str], labels: List[int], split: str, tokenizer, max_length: int):
        self.labels = labels
        encodings = tokenizer(
            sequences,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        print(f"[{split.upper()}] 样本数: {len(self)}, 已 padding 到长度: {self.input_ids.shape[1]}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


@torch.no_grad()
def extract_embeddings_for_subset(
    model,
    sequences: List[str],
    labels: List[int],
    tokenizer,
    device,
    max_length: int,
    batch_size: int = PER_DEVICE_EVAL_BATCH_SIZE,
    subset_name: str = "subset"
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    dataset = humanSpeciesDataset(
        sequences, labels, split=subset_name, tokenizer=tokenizer, max_length=max_length
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    embeddings = []
    labels_all = []
    print(f"[{subset_name}] 提取 embedding | 样本数: {len(sequences):,} | seq_len: {max_length}")

    for batch in tqdm(dataloader, desc=f"Extract {subset_name}"):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        
        if isinstance(outputs, tuple):
            if len(outputs) > 1 and isinstance(outputs[1], tuple):
                hidden_states = outputs[1][-1]
            else:
                hidden_states = outputs[0]
        else:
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
    print(f"[{subset_name}] 完成 → emb shape: {embeddings.shape}")
    return embeddings, labels_all


def zero_shot_with_same_split(
    train_emb: np.ndarray, train_lbl: np.ndarray,
    test_emb: np.ndarray, test_lbl: np.ndarray
) -> Tuple[Dict, np.ndarray]:
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        bootstrap=True
    )
    print("训练 Random Forest (zero-shot) ...")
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


def preprocess_logits_for_metrics(logits: Any, labels: Any):
    if isinstance(logits, tuple):
        logits = logits[0]
    if logits.dim() == 3:
        logits = logits[:, 0, :]
    return logits

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_macro": precision_score(labels, preds, average='macro', zero_division=0),
        "recall_macro": recall_score(labels, preds, average='macro', zero_division=0),
        "f1_macro": f1_score(labels, preds, average='macro', zero_division=0),
        "mcc": matthews_corrcoef(labels, preds),
    }


class MemoryTimeCallback(TrainerCallback):
    def __init__(self, stats_file):
        self.stats_file = stats_file
        self.start_time = None
        self.peak_mem_mib = 0.0
        self.peak_mem_gb = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            current_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            self.peak_mem_mib = max(self.peak_mem_mib, current_mib)
            self.peak_mem_gb = current_mib / 1024

    def on_train_end(self, args, state, control, **kwargs):
        total_time = time.time() - self.start_time
        with open(self.stats_file, "a", encoding="utf-8") as f:
            f.write(f"训练完成。\n")
            f.write(f"总训练时间: {total_time:.2f} 秒\n")
            if torch.cuda.is_available():
                f.write(f"峰值 GPU 内存 (MiB): {self.peak_mem_mib:.2f} MiB\n")
                f.write(f"峰值 GPU 内存 (GB):  {self.peak_mem_gb:.2f} GB\n")
            else:
                f.write("无 GPU 可用，未记录显存占用\n")
            f.write("=" * 60 + "\n")

def evaluate_model_finetune(trainer, dataset, name="评估"):
    metrics = trainer.evaluate(dataset)
    pred_output = trainer.predict(dataset)
    preds = np.argmax(pred_output.predictions, axis=1)
    labels = pred_output.label_ids
    cm = confusion_matrix(labels, preds)
    print(f"\n=== {name} 结果 (fine-tune head) ===")
    print(f"准确率 : {metrics.get('eval_accuracy', 'N/A'):.4f}")
    print(f"Precision (macro): {metrics.get('eval_precision_macro', 'N/A'):.4f}")
    print(f"Recall (macro): {metrics.get('eval_recall_macro', 'N/A'):.4f}")
    print(f"F1 (macro): {metrics.get('eval_f1_macro', 'N/A'):.4f}")
    print(f"MCC : {metrics.get('eval_mcc', 'N/A'):.4f}")
    return metrics, cm

def save_benchmark_results(finetune_metrics, zero_metrics, finetune_cm, zero_cm, species_names):
    data = [
        {
            "Model": "DNABERT2",
            "Setting": "Fine-tuned",
            "Accuracy": f"{finetune_metrics.get('eval_accuracy', 0):.4f}",
            "Precision_macro": f"{finetune_metrics.get('eval_precision_macro', 0):.4f}",
            "Recall_macro": f"{finetune_metrics.get('eval_recall_macro', 0):.4f}",
            "F1_macro": f"{finetune_metrics.get('eval_f1_macro', 0):.4f}",
            "MCC": f"{finetune_metrics.get('eval_mcc', 0):.4f}",
        },
        {
            "Model": "DNABERT2",
            "Setting": "Zero-shot (mean-pool + RF)",
            "Accuracy": f"{zero_metrics['accuracy']:.4f}",
            "Precision_macro": f"{zero_metrics['precision_macro']:.4f}",
            "Recall_macro": f"{zero_metrics['recall_macro']:.4f}",
            "F1_macro": f"{zero_metrics['f1_macro']:.4f}",
            "MCC": f"{zero_metrics['mcc']:.4f}",
        }
    ]
    pd.DataFrame(data).to_csv(RESULT_CSV, index=False)
    print(f"\n性能表格已保存 → {RESULT_CSV}")

    with open(RESULT_CM, "w", encoding="utf-8") as f:
        f.write("类别对应（0~4）：\n")
        for i, sp in enumerate(species_names):
            f.write(f"{i} = {sp}\n")
        f.write("\nZero-shot (mean-pool + Random Forest) 混淆矩阵:\n")
        f.write(str(zero_cm) + "\n\n")
        f.write("Fine-tuned 混淆矩阵:\n")
        f.write(str(finetune_cm) + "\n")
    print(f"混淆矩阵已保存 → {RESULT_CM}")


def main():
    set_all_seeds()

    all_sequences, all_labels, species_names = load_csv_data(CSV_PATH)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=True,
    )

    print("\n=== 计算全局最长 token 长度 ===")
    raw_enc = tokenizer(
        all_sequences,
        add_special_tokens=True,
        truncation=False,
        return_tensors=None
    )
    global_max = max(len(ids) for ids in raw_enc["input_ids"])
    print(f"原始最长 token 长度: {global_max}")
    buffer = 32
    MAX_LENGTH = min(global_max + buffer, 1024)
    print(f"最终设定 max_length = {MAX_LENGTH}")

    indices = np.arange(len(all_labels))
    train_idx, temp_idx, _, _ = train_test_split(
        indices, all_labels, test_size=0.2, stratify=all_labels, random_state=SEED
    )
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx, [all_labels[i] for i in temp_idx],
        test_size=0.5, stratify=[all_labels[i] for i in temp_idx], random_state=SEED
    )
    print(f"划分 → train:{len(train_idx):4d} | val:{len(val_idx):4d} | test:{len(test_idx):4d}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    print("\n=== Zero-shot: 加载纯 backbone 提取 embedding ===")
    model = transformers.AutoModel.from_pretrained(
        MODEL_PATH,
        output_hidden_states=True,
        trust_remote_code=True
    ).to(device)

    train_emb, train_lbl = extract_embeddings_for_subset(
        model, [all_sequences[i] for i in train_idx], [all_labels[i] for i in train_idx],
        tokenizer, device, MAX_LENGTH, subset_name="TRAIN"
    )
    val_emb, val_lbl = extract_embeddings_for_subset(
        model, [all_sequences[i] for i in val_idx], [all_labels[i] for i in val_idx],
        tokenizer, device, MAX_LENGTH, subset_name="VAL"
    )
    test_emb, test_lbl = extract_embeddings_for_subset(
        model, [all_sequences[i] for i in test_idx], [all_labels[i] for i in test_idx],
        tokenizer, device, MAX_LENGTH, subset_name="TEST"
    )

    del model
    torch.cuda.empty_cache()

    print("\n" + "="*70)
    print("ZERO-SHOT 评估 (mean-pool + RF，使用相同划分)")
    zero_metrics, zero_cm = zero_shot_with_same_split(
        train_emb, np.array(train_lbl),
        test_emb, np.array(test_lbl)
    )
    print("\nZero-shot 结果:")
    for k, v in zero_metrics.items():
        print(f" {k:<18}: {v:.4f}")

    
    print("\n" + "="*70)
    print("准备模型进行微调...")

    train_dataset = humanSpeciesDataset(
        [all_sequences[i] for i in train_idx],
        [all_labels[i] for i in train_idx],
        "train", tokenizer, MAX_LENGTH
    )
    val_dataset = humanSpeciesDataset(
        [all_sequences[i] for i in val_idx],
        [all_labels[i] for i in val_idx],
        "val", tokenizer, MAX_LENGTH
    )
    test_dataset = humanSpeciesDataset(
        [all_sequences[i] for i in test_idx],
        [all_labels[i] for i in test_idx],
        "test", tokenizer, MAX_LENGTH
    )

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=5,
        trust_remote_code=True
    ).to(device)

    training_args = TrainingArguments(
        run_name="DNABERT2_human_species5",
        optim="adamw_torch",
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_steps=500,
        eval_steps=500,
        evaluation_strategy="steps",
        save_strategy="steps",
        warmup_ratio=0.0,
        warmup_steps=0,
        weight_decay=0.01,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        seed=SEED,
        ddp_find_unused_parameters=False,
    )

    callbacks = [
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=EARLY_STOPPING_THRESHOLD
        ),
        MemoryTimeCallback(RESULT_STATS),
    ]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
    )

    print("\n开始微调...")
    trainer.train()

    print("\n" + "="*70)
    print("微调后评估")
    finetune_metrics, finetune_cm = evaluate_model_finetune(trainer, test_dataset, "微调后")

    save_benchmark_results(finetune_metrics, zero_metrics, finetune_cm, zero_cm, species_names)
    print("\n全部完成。结果保存在:", RESULT_DIR)

if __name__ == "__main__":
    main()