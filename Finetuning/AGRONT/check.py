
import os
from transformers import AutoTokenizer
from Bio import SeqIO


MODEL_PATH = "./model/AGRONT/model"  # 你的模型路径
FASTA_PROMOTER = "./data/data1/osa_promoter_20000.fasta"  # 随便一个 fasta 文件取第一个样本


print("正在加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    
)

print(f"\nTokenizer 类: {tokenizer.__class__.__name__}")
print(f"Tokenizer vocab_size: {len(tokenizer)}")
print(f"Tokenizer 是否使用快速版: {tokenizer.is_fast}")


special_tokens = {
    "bos_token": tokenizer.bos_token,
    "bos_token_id": tokenizer.bos_token_id,
    "eos_token": tokenizer.eos_token,
    "eos_token_id": tokenizer.eos_token_id,
    "cls_token": tokenizer.cls_token,
    "cls_token_id": tokenizer.cls_token_id,
    "sep_token": tokenizer.sep_token,
    "sep_token_id": tokenizer.sep_token_id,
    "pad_token": tokenizer.pad_token,
    "pad_token_id": tokenizer.pad_token_id,
    "unk_token": tokenizer.unk_token,
    "unk_token_id": tokenizer.unk_token_id,
    "mask_token": tokenizer.mask_token,
    "mask_token_id": tokenizer.mask_token_id,
}

print("\n特殊 token 配置:")
for name, value in special_tokens.items():
    print(f"  {name:15}: {value}")


vocab_files = ["vocab.txt", "tokenizer.json", "merges.txt", "added_tokens.json"]
print("\n模型目录中的词表文件:")
found_vocab = False
for f in vocab_files:
    path = os.path.join(MODEL_PATH, f)
    if os.path.exists(path):
        print(f"  [存在] {f} (大小: {os.path.getsize(path)} bytes)")
        found_vocab = True
    else:
        print(f"  [缺失] {f}")

if not found_vocab:
    print("  警告: 未找到任何本地词表文件，可能是从 Hugging Face Hub 加载的")


print("\n读取第一个 promoter 样本...")
records = list(SeqIO.parse(FASTA_PROMOTER, "fasta"))
if len(records) == 0:
    raise ValueError("FASTA 文件为空！")
first_seq = str(records[0].seq).upper()
print(f"第一个样本长度: {len(first_seq)}")
print(f"序列预览: {first_seq[:100]}...")


encoded_default = tokenizer(
    first_seq,
    add_special_tokens=True,
    truncation=False,
    return_tensors="pt"
)
input_ids_default = encoded_default["input_ids"][0]

print(f"\n[默认 add_special_tokens=True] tokenized length: {len(input_ids_default)}")
print(f"前10个 token ids: {input_ids_default[:10].tolist()}")
print(f"后10个 token ids: {input_ids_default[-10:].tolist()}")


has_eos_default = tokenizer.eos_token_id in input_ids_default
has_bos_default = tokenizer.bos_token_id in input_ids_default if tokenizer.bos_token_id is not None else False

print(f"默认情况下是否包含 <eos>: {has_eos_default}")
print(f"默认情况下是否包含 <bos>: {has_bos_default}")


encoded_no_special = tokenizer(
    first_seq,
    add_special_tokens=False,
    truncation=False,
    return_tensors="pt"
)
input_ids_no = encoded_no_special["input_ids"][0]

print(f"\n[add_special_tokens=False] tokenized length: {len(input_ids_no)}")
print(f"前10个 token ids: {input_ids_no[:10].tolist()}")
print(f"后10个 token ids: {input_ids_no[-10:].tolist()}")

has_eos_no = tokenizer.eos_token_id in input_ids_no if tokenizer.eos_token_id is not None else False
has_bos_no = tokenizer.bos_token_id in input_ids_no if tokenizer.bos_token_id is not None else False

print(f"关闭特殊 token 后是否包含 <eos>: {has_eos_no}")
print(f"关闭特殊 token 后是否包含 <bos>: {has_bos_no}")


print("\n" + "="*60)
print("总结与建议:")
if tokenizer.eos_token_id is not None or tokenizer.bos_token_id is not None:
    print("→ 你的 tokenizer 配置了 <eos> 或 <bos>，默认会添加。")
    print("→ 建议在正式代码中使用: add_special_tokens=False")
    print("   tokenizer(..., add_special_tokens=False)")
else:
    print("→ 你的 tokenizer 未定义 <eos>/<bos>，默认不会添加，很好！")

print("→ 如果想彻底避免特殊 token，推荐始终使用 add_special_tokens=False")
print("→ 生物序列模型（如 ESM、AGRONT）通常不需要 <bos>/<eos>，直接喂原始序列即可")