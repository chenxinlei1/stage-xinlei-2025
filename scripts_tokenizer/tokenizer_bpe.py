"""
Usage:
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 \
python tokenizer_bpe.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.txt \
  --out_dir ../tokenizer/guwen_tokenizer_bpe \
  --sample_ratio 0.1   # 抽样比例，默认0.1=10%
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")  # 再降到1，峰值更低

import argparse
import random
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers, decoders
from transformers import PreTrainedTokenizerFast

def iter_sample_lines(path, prob=0.1, max_lines=None):
    """行级随机抽样迭代器：prob=抽样比例；max_lines可再设一个硬上限"""
    taken = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if prob >= 1.0 or random.random() < prob:
                yield line.rstrip("\n")
                taken += 1
                if max_lines is not None and taken >= max_lines:
                    break

def train_bpe(corpus_path: str, out_dir: str, sample_ratio: float = 0.1, max_lines: int | None = None):
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    # 1) BPE（byte_fallback 稳定）
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))

    # 2) 规范化 + Byte-level 预分词 + 解码器
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # 3) 训练器（小 alphabet + 适度频次阈值，降内存）
    trainer = trainers.BpeTrainer(
        vocab_size=32000,
        min_frequency=20,                               # 比10再高一点更省内存
        limit_alphabet=256,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"],
    )

    # 4) 用抽样迭代器训练（不会把全量读进内存）
    iterator = iter_sample_lines(corpus_path, prob=sample_ratio, max_lines=max_lines)
    tokenizer.train_from_iterator(iterator, trainer=trainer)

    # 5) 保存
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "guwen_bpe_tokenizer.json")
    tokenizer.save(raw_path)
    print(f"Saved raw tokenizer: {raw_path}")

    hf_dir = os.path.join(out_dir, "hf_tokenizer")
    os.makedirs(hf_dir, exist_ok=True)
    fast_tok = PreTrainedTokenizerFast(tokenizer_file=raw_path)
    fast_tok.add_special_tokens({
        "unk_token": "[UNK]",
        "pad_token": "[PAD]",
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "mask_token": "[MASK]",
    })
    fast_tok.save_pretrained(hf_dir)
    print(f"Saved HuggingFace tokenizer at: {hf_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--sample_ratio", type=float, default=0.1)  # 10% 默认
    parser.add_argument("--max_lines", type=int, default=None)      # 再加一道行数上限
    args = parser.parse_args()
    train_bpe(args.corpus, args.out_dir, args.sample_ratio, args.max_lines)
