#!/usr/bin/env python
# coding=utf-8

import os
# Désactivation complète de Weights & Biases
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_SILENT"] = "true"

import unicodedata
from pathlib import Path
import itertools
import numpy as np
import datasets
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments, Trainer, AutoConfig
)
import torch
from sklearn.metrics import classification_report



# ================================================================
#  Dossiers du corpus : textes traditionnels (trad) / simplifiés (simp)
# ================================================================

CORPUS_PATHS = {
    "trad": {
        "train": "/home/xinlei/dataset/CHisIEC/data/ner/fan/train.txt",
        "dev":   "/home/xinlei/dataset/CHisIEC/data/ner/fan/dev.txt",
        "test":  "/home/xinlei/dataset/CHisIEC/data/ner/fan/test.txt",
    },
    "simp": {
        "train": "/home/xinlei/dataset/CHisIEC/data/ner/jian/train.txt",
        "dev":   "/home/xinlei/dataset/CHisIEC/data/ner/jian/dev.txt",
        "test":  "/home/xinlei/dataset/CHisIEC/data/ner/jian/test.txt",
    },
}


# ================================================================
#  Liste complète des modèles utilisés (identique au pipeline POS)
# ================================================================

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


# ================================================================
#  Paramètres d'entraînement
# ================================================================

MAX_LEN = 512
BATCH_SIZE = 16
EPOCHS = 5
LR = 3e-5



# ================================================================
#  Lecture des fichiers CoNLL (1 caractère / 1 ligne)
# ================================================================

def read_conll(path: str) -> Dataset:
    tokens, tags = [], []
    cur_tok, cur_tag = [], []

    with open(path, encoding="utf8") as f:
        for line in f:
            s = line.strip()
            # Ligne vide = fin d'une phrase
            if s == "":
                if cur_tok:
                    tokens.append(cur_tok)
                    tags.append(cur_tag)
                    cur_tok, cur_tag = [], []
                continue

            parts = s.split()
            if len(parts) == 1:
                w, t = parts[0], "O"
            else:
                w, t = parts[0], parts[1]

            cur_tok.append(w)
            cur_tag.append(t)

    # Dernière phrase éventuelle
    if cur_tok:
        tokens.append(cur_tok)
        tags.append(cur_tag)

    return Dataset.from_dict({"tokens": tokens, "ner_tags": tags})



# ================================================================
#  Extraction de la liste des étiquettes BIOES
# ================================================================

def build_labels(ds: Dataset):
    label_set = set(itertools.chain.from_iterable(ds["ner_tags"]))
    return sorted(label_set)



# ================================================================
#  Tokenisation + Alignement des labels caractère → sous-tokens
# ================================================================

def make_tok_fn(tokenizer, label2id):
    def tok_fn(ex):
        enc = tokenizer(
            ex["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LEN
        )
        wids = enc.word_ids()

        labels = []
        for w in wids:
            if w is None:
                labels.append(-100)
            else:
                labels.append(label2id[ex["ner_tags"][w]])

        enc["labels"] = labels
        return enc

    return tok_fn



# ================================================================
#  Nettoyage simple : suppression des lignes vides
# ================================================================

def clean_file(path_in, path_out):
    lines = []
    with open(path_in, encoding="utf8") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    Path(path_out).write_text("\n".join(lines), encoding="utf8")
    print(f"Cleaned → {path_out} ({len(lines)} lines)")



# ================================================================
#  Évaluation finale (comparaison ligne par ligne)
# ================================================================

def evaluate_with_gold(pred_path, gold_path):

    def norm(s):
        s = unicodedata.normalize("NFKC", s).replace("／", "/")
        return " ".join(s.strip().split())

    def parse(line):
        return [tok.rsplit("/",1)[1] for tok in line.split()]

    pred_lines = [norm(x) for x in open(pred_path, encoding="utf8")]
    gold_lines = [norm(x) for x in open(gold_path, encoding="utf8")]

    if len(pred_lines) != len(gold_lines):
        raise ValueError(f"Line mismatch: pred={len(pred_lines)}, gold={len(gold_lines)}")

    pred_all, gold_all = [], []
    for p, g in zip(pred_lines, gold_lines):
        pred_all += parse(p)
        gold_all += parse(g)

    print("TOTAL samples =", len(pred_all))
    print(classification_report(gold_all, pred_all, digits=4))



# ================================================================
#  Boucle principale : entraînement puis test (simp + trad)
# ================================================================

for split, paths in CORPUS_PATHS.items():

    train_ds = read_conll(paths["train"])
    dev_ds   = read_conll(paths["dev"])
    test_ds  = read_conll(paths["test"])

    # Construction du jeu des étiquettes
    combined = concatenate_datasets([train_ds, dev_ds])
    label_list = build_labels(combined)
    label2id   = {l:i for i,l in enumerate(label_list)}
    id2label   = {i:l for l,i in label2id.items()}

    # ------------------------------------------------------------------
    # Pour chaque modèle de la liste, entraînement + prédiction + éval
    # ------------------------------------------------------------------
    for model_name in MODEL_GROUPS[split]:

        print(f"\n==============================")
        print(f"NER — split={split}, modèle={model_name}")
        print("==============================")

        # --------------------------------------------------------------
        # Initialisation du modèle (incluant le modèle local personnel)
        # --------------------------------------------------------------
        if model_name == "custom_local_ckpt":
            ckpt_path = "./modernbert_hf_basique"
            if not Path(ckpt_path).exists():
                print(f"[Attention] modèle local introuvable : {ckpt_path}")
                continue

            tokenizer = AutoTokenizer.from_pretrained(ckpt_path, use_fast=True)
            config = AutoConfig.from_pretrained(
                ckpt_path,
                num_labels=len(label_list),
                id2label=id2label,
                label2id=label2id,
                trust_remote_code=True
            )
            model = AutoModelForTokenClassification.from_pretrained(
                ckpt_path, config=config, trust_remote_code=True
            )

        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                num_labels=len(label_list),
                id2label=id2label,
                label2id=label2id,
            )

        # Tokenisation des données
        tok_fn     = make_tok_fn(tokenizer, label2id)
        tok_train  = train_ds.map(tok_fn, remove_columns=train_ds.column_names)
        tok_dev    = dev_ds.map(tok_fn, remove_columns=dev_ds.column_names)

        # Dossier de sortie organisé par split / modèle
        base_dir = Path("/home/xinlei/model/ner")
        out_dir  = base_dir / split / model_name.replace("/", "_")
        out_dir.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------------
        # Entraînement
        # --------------------------------------------------------------
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=out_dir,
                num_train_epochs=EPOCHS,
                per_device_train_batch_size=BATCH_SIZE,
                per_device_eval_batch_size=BATCH_SIZE,
                learning_rate=LR,
                warmup_ratio=0.1,
                weight_decay=0.01,
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=2,
                logging_steps=50,
                report_to="tensorboard",
                logging_dir=f"{out_dir}/tb_logs",
            ),
            train_dataset=tok_train,
            eval_dataset=tok_dev,
            tokenizer=tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer)
        )

        trainer.train()


        # --------------------------------------------------------------
        # Prédiction sur le jeu de test
        # --------------------------------------------------------------
        model.eval()
        all_pred = []

        for chars in test_ds["tokens"]:

            # Première tokenisation : utile pour word_ids
            enc = tokenizer(
                chars,
                is_split_into_words=True,
                truncation=True,
                max_length=MAX_LEN,
            )
            wids = enc.word_ids()

            # Deuxième version : avec tenseurs (entrée du modèle)
            inp = tokenizer(
                chars,
                is_split_into_words=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt"
            )
            inp = {k:v.to(model.device) for k,v in inp.items()}

            with torch.no_grad():
                logits = model(**inp).logits

            pred_ids = logits.argmax(dim=-1).squeeze().tolist()

            # Reconstruction des étiquettes caractère par caractère
            tags = []
            last = None
            for idx, w in enumerate(wids):
                if w is None or w == last:
                    continue
                tags.append(id2label[pred_ids[idx]])
                last = w

            all_pred.append(tags)


        # --------------------------------------------------------------
        # Sauvegarde des prédictions en format texte
        # --------------------------------------------------------------
        pred_lines = [
            " ".join(f"{c}/{t}" for c,t in zip(chars, tags))
            for chars,tags in zip(test_ds["tokens"], all_pred)
        ]

        pred_file = Path(out_dir) / "test_pred.txt"
        pred_file.write_text("\n".join(pred_lines), encoding="utf8")

        pred_clean = Path(out_dir) / "test_pred_clean.txt"
        clean_file(pred_file, pred_clean)


        # --------------------------------------------------------------
        # Conversion du GOLD CoNLL → une phrase par ligne
        # --------------------------------------------------------------
        gold_sents = []
        buf = []

        with open(paths["test"], encoding="utf8") as f:
            for line in f:
                s = line.strip()
                if s == "":
                    if buf:
                        gold_sents.append(" ".join(buf))
                        buf = []
                    continue

                parts = s.split()
                ch = parts[0]
                tg = parts[1] if len(parts)>1 else "O"
                buf.append(f"{ch}/{tg}")

        if buf:
            gold_sents.append(" ".join(buf))

        gold_oneline = Path(out_dir) / "test_gold_oneline.txt"
        gold_oneline.write_text("\n".join(gold_sents), encoding="utf8")


        # --------------------------------------------------------------
        # Évaluation finale
        # --------------------------------------------------------------
        print("\nÉvaluation :")
        evaluate_with_gold(pred_clean, gold_oneline)
