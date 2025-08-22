"""
Usage:
    python tokenizer_basique.py   
        --corpus ../dataset/daizhigev20/merged_daizhige.txt   
        --out_dir ../tokenizer2/guwen_tokenizer_char
"""

import argparse
import os
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, Regex
from transformers import PreTrainedTokenizerFast

def train_char_tokenizer(corpus_path: str, out_dir: str):
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    # 1) WordLevel + UNK
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))

    # 2) Découpage caractère par caractère : correspond à tous les caractères (y compris les sauts de ligne)
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"[\s\S]"),
        behavior="isolated",
    )

    # 3) Entraîneur (caractère par caractère suffit, pas besoin d’un grand vocabulaire)
    trainer = trainers.WordLevelTrainer(
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )

    # 4) Entraînement
    tokenizer.train([corpus_path], trainer)

    # 5) Sauvegarder au format original de tokenizers
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "guwen_char_tokenizer.json")
    tokenizer.save(raw_path)
    print(f"Saved raw tokenizer: {raw_path}")

    # 6) Conversion au format Hugging Face
    hf_dir = os.path.join(out_dir, "hf_tokenizer")
    os.makedirs(hf_dir, exist_ok=True)

    fast_tok = PreTrainedTokenizerFast(tokenizer_file=raw_path)

    fast_tok.add_special_tokens({
        "unk_token": "[UNK]",
        "pad_token": "[PAD]",
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "mask_token": "[MASK]"
    })

    fast_tok.save_pretrained(hf_dir)
    print(f"Saved HuggingFace tokenizer at: {hf_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    args = parser.parse_args()
    train_char_tokenizer(args.corpus, args.out_dir)
