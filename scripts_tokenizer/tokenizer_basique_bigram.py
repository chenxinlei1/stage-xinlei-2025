# python tokenizer_basique_bigram.py \
#   --corpus ../dataset/daizhigev20/merged_daizhige.txt \
#   --out_dir ../tokenizer/guwen_tokenizer_bigram \
#   --min_len 1


import argparse
import os
from typing import Iterator, List

from tokenizers import Tokenizer, models, trainers
from transformers import PreTrainedTokenizerFast

def bigram_stream_single_file(fp: str, min_len: int = 1) -> Iterator[List[str]]:
    if not (os.path.exists(fp) and os.path.isfile(fp) and fp.endswith(".txt")):
        raise FileNotFoundError(f"Not a valid .txt file: {fp}")
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read() or ""
    text = text.replace("\r", "")
    for seg in text.split("\n"):
        seg = seg.strip()
        if len(seg) < min_len:
            continue
        n = len(seg)
        if n == 1:
            yield [seg]
        else:
            toks = [seg[i:i+2] for i in range(n - 1)] + [seg[-1]]
            yield toks

def train_bigram_tokenizer(corpus_path: str, out_dir: str, min_len: int = 1):
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    trainer = trainers.WordLevelTrainer(
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )
    stream = bigram_stream_single_file(corpus_path, min_len=min_len)
    tokenizer.train_from_iterator(stream, trainer=trainer)

    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "guwen_bigram_tokenizer.json")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="Fichier .txt unique (par ex. merged_daizhige.txt)")
    ap.add_argument("--out_dir", required=True, help="Répertoire de sortie")
    ap.add_argument("--min_len", type=int, default=1, help="Filtrer les lignes trop courtes (par défaut 1)")

    args = ap.parse_args()
    train_bigram_tokenizer(args.corpus, args.out_dir, min_len=args.min_len)

if __name__ == "__main__":
    main()
