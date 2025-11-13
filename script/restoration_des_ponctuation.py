#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Final Version — Punctuation Restoration with Sliding Window
Supports: simp + trad, all your model groups, unlimited test length
"""

import os
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_SILENT"] = "true"

from pathlib import Path
import unicodedata
import itertools
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    AutoConfig, Trainer, TrainingArguments,
    DataCollatorForTokenClassification
)
from sklearn.metrics import classification_report


# ============================================================
# 1) PUNCTUATION LABELS
# ============================================================

PUNCTUATIONS = ["，", "。", "、", "？", "！", "；", "：", "「", "」", "《", "》"]

PUNC2ID = {"": 0}
for i, p in enumerate(PUNCTUATIONS, start=1):
    PUNC2ID[p] = i

ID2PUNC = {i: p for p, i in PUNC2ID.items()}
NUM_LABELS = len(PUNC2ID)   # =12


# ============================================================
# 2) DATA PATHS
# ============================================================

CORPUS_PATHS = {
    "trad": {
        "train": "/home/xinlei/dataset/Twenty-Four-Histories/trad/train.txt",
        "dev":   "/home/xinlei/dataset/Twenty-Four-Histories/trad/valid.txt",
        "test":  "/home/xinlei/dataset/Twenty-Four-Histories/trad/test.txt",
    },
    "simp": {
        "train": "/home/xinlei/dataset/Twenty-Four-Histories/simp/train.txt",
        "dev":   "/home/xinlei/dataset/Twenty-Four-Histories/simp/valid.txt",
        "test":  "/home/xinlei/dataset/Twenty-Four-Histories/simp/test.txt",
    }
}


# ============================================================
# 3) MODEL GROUPS
# ============================================================

MODEL_GROUPS = {
    "trad": [
        "custom_local_ckpt",
        "SIKU-BERT/sikuroberta",
        "SIKU-BERT/sikubert",
        "Jihuai/Bert-ancient-chinese",
        "ethanyt/guwenbert-base",
        "hsc748NLP/GujiBERT_jian",
        "hsc748NLP/GujiRoBERTa_jian",
        "hfl/chinese-roberta-wwm-ext",
        "bert-base-chinese",
        "hsc748NLP/GujiBERT_jian_fan",
        "hsc748NLP/GujiRoBERTa_jian_fan",
        "KoichiYasuoka/roberta-classical-chinese-base-char",
        "hsc748NLP/GujiBERT_fan",
        "hsc748NLP/GujiRoBERTa_fan",
    ],
    "simp": [
        "custom_local_ckpt",
        "SIKU-BERT/sikuroberta",
        "SIKU-BERT/sikubert",
        "Jihuai/Bert-ancient-chinese",
        "ethanyt/guwenbert-base",
        "hsc748NLP/GujiBERT_jian",
        "hsc748NLP/GujiRoBERTa_jian",
        "hfl/chinese-roberta-wwm-ext",
        "bert-base-chinese",
        "hsc748NLP/GujiBERT_jian_fan",
        "hsc748NLP/GujiRoBERTa_jian_fan",
        "KoichiYasuoka/roberta-classical-chinese-base-char",
        "hsc748NLP/GujiBERT_fan",
        "hsc748NLP/GujiRoBERTa_fan",
    ],
}


# ============================================================
# 4) GOLD LABEL EXTRACTION
# ============================================================

def extract_gold_labels(line):
    chars = []
    labels = []
    L = len(line)
    i = 0

    while i < L:
        ch = line[i]

        if ch in PUNC2ID:
            i += 1
            continue

        chars.append(ch)

        if i + 1 < L and line[i+1] in PUNC2ID:
            labels.append(PUNC2ID[line[i+1]])
        else:
            labels.append(0)

        i += 1

    return chars, labels


def load_dataset(path):
    records = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chars, labels = extract_gold_labels(line)
            records.append({"tokens": chars, "labels": labels})
    return Dataset.from_list(records)


# ============================================================
# 5) TOKENIZER FN
# ============================================================

def make_tok_fn(tokenizer):
    def tok_fn(ex):
        enc = tokenizer(
            ex["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=512,
        )
        wids = enc.word_ids()
        lab = [(ex["labels"][w] if w is not None else -100) for w in wids]
        enc["labels"] = lab
        return enc
    return tok_fn


# ============================================================
# 6) SLIDING WINDOW PREDICTION
# ============================================================

def predict_with_sliding_window(model, tokenizer, chars,
                                max_len=512, window=480, stride=400):

    all_tags = [None] * len(chars)
    N = len(chars)
    start = 0

    while start < N:
        end = min(start + window, N)
        chunk = chars[start:end]

        # tokenizer -> word_ids
        enc = tokenizer(chunk, is_split_into_words=True,
                        truncation=True, max_length=max_len)
        wids = enc.word_ids()

        inp = tokenizer(chunk, is_split_into_words=True,
                        truncation=True, max_length=max_len,
                        return_tensors="pt")
        inp = {k: v.to(model.device) for k, v in inp.items()}

        with torch.no_grad():
            logits = model(**inp).logits

        pred_ids = logits.argmax(dim=-1).squeeze().tolist()

        # 🔥 FIX: 如果 squeeze 后变成整数，则转回 list
        if isinstance(pred_ids, int):
            pred_ids = [pred_ids]

        # build one chunk result
        tags = []
        last = None
        for i, w in enumerate(wids):
            if w is None or w == last:
                continue
            # 防止 pred_ids 长度不足
            if i < len(pred_ids):
                tags.append(pred_ids[i])
            else:
                tags.append(0)
            last = w

        # write to full sequence
        for i, t in enumerate(tags):
            if start + i < len(all_tags):
                all_tags[start + i] = t

        start += stride

    all_tags = [0 if t is None else t for t in all_tags]
    return all_tags



# ============================================================
# 7) INSERT PUNCTUATION
# ============================================================

def insert_punctuation(chars, tags):
    out = []
    for c, t in zip(chars, tags):
        out.append(c)
        if t != 0:
            out.append(ID2PUNC[t])
    return "".join(out)


# ============================================================
# 8) EVALUATION
# ============================================================

def evaluate(pred_all, gold_all):
    pred_flat = list(itertools.chain.from_iterable(pred_all))
    gold_flat = list(itertools.chain.from_iterable(gold_all))

    labels_used = list(range(1, NUM_LABELS))   # 不包含 0 (无标点)
    names = [ID2PUNC[i] for i in labels_used]

    print(classification_report(
        gold_flat, pred_flat,
        labels=labels_used,
        target_names=names,
        digits=4
    ))



# ============================================================
# 9) MAIN LOOP
# ============================================================

MAX_LEN = 512
BATCH = 16
EPOCHS = 3
LR = 3e-5

for split in ["simp", "trad"]:
    print(f"\n================ Split = {split} =================")

    paths = CORPUS_PATHS[split]

    train_ds = load_dataset(paths["train"])
    dev_ds   = load_dataset(paths["dev"])
    test_ds  = load_dataset(paths["test"])

    gold_all = test_ds["labels"]

    for model_name in MODEL_GROUPS[split]:

        print(f"\n----- Training model: {model_name} -----")

        if model_name == "custom_local_ckpt":
            ckpt = "./modernbert_hf_basique"
            tokenizer = AutoTokenizer.from_pretrained(ckpt)
            config = AutoConfig.from_pretrained(
                ckpt, num_labels=NUM_LABELS,
                id2label=ID2PUNC, label2id=PUNC2ID,
                trust_remote_code=True
            )
            model = AutoModelForTokenClassification.from_pretrained(
                ckpt, config=config, trust_remote_code=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                num_labels=NUM_LABELS,
                id2label=ID2PUNC,
                label2id=PUNC2ID,
            )

        # tokenization
        tok_fn = make_tok_fn(tokenizer)
        tok_train = train_ds.map(tok_fn, remove_columns=train_ds.column_names)
        tok_dev   = dev_ds.map(tok_fn, remove_columns=dev_ds.column_names)

        out_dir = Path(f"/home/xinlei/model/punc/{split}/{model_name.replace('/', '_')}")
        out_dir.mkdir(parents=True, exist_ok=True)

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(out_dir),
                num_train_epochs=EPOCHS,
                per_device_train_batch_size=BATCH,
                per_device_eval_batch_size=BATCH,
                learning_rate=LR,
                eval_strategy="epoch",
                save_strategy="epoch",
                logging_steps=50,
                report_to="tensorboard",
                logging_dir=str(out_dir/"tb_logs"),
            ),
            train_dataset=tok_train,
            eval_dataset=tok_dev,
            tokenizer=tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer)
        )

        trainer.train()

        # ============================================================
        # PREDICTION with sliding window
        # ============================================================

        print("→ Predicting test set...")

        pred_all = []
        for ex in test_ds:
            chars = ex["tokens"]
            tags = predict_with_sliding_window(model, tokenizer, chars)
            pred_all.append(tags)

        # ============================================================
        # WRITE predicted text
        # ============================================================

        pred_sentences = [
            insert_punctuation(ex["tokens"], tags)
            for ex, tags in zip(test_ds, pred_all)
        ]

        out_pred = out_dir / "test_predicted.txt"
        out_pred.write_text("\n".join(pred_sentences), encoding="utf8")
        print(f"✓ Saved prediction: {out_pred}")

        # also save gold text
        out_gold = out_dir / "test_gold.txt"
        gold_text = [
            insert_punctuation(ex["tokens"], gold_tags)
            for ex, gold_tags in zip(test_ds, gold_all)
        ]
        out_gold.write_text("\n".join(gold_text), encoding="utf8")
        print(f"✓ Saved gold text: {out_gold}")

        # ============================================================
        # EVALUATION
        # ============================================================

        print("\nÉvaluation du modèle :")
        evaluate(pred_all, gold_all)
        print("\n--------------------------------------------\n")
