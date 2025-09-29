#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Usage:
python tokenizer_bpe_decomp.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.txt \
  --out_dir ../tokenizer/guwen_tokenizer_bpe_decomp \
  --decomp ../dataset/ids/IDS-UCS-Basic.txt \
  --vocab_size 16000
"""

import argparse
import os
import csv
import json
import unicodedata
from typing import Dict, List, Tuple

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, Regex, NormalizedString
from tokenizers import normalizers
from transformers import PreTrainedTokenizerFast


# ==============================
# Utilitaires : lecture / écriture du mapping IDS
# ==============================
def load_decomposition_ids(path: str) -> Dict[str, List[str]]:
    """
    Lire IDS-UCS-Basic.txt (ou TSV similaire) :
    - Ignorer les lignes commençant par ';'
    - 2e colonne = caractère (un seul)
    - 3e colonne = partie droite IDS (on enlève les espaces mais on garde les symboles structurels)
    """
    d: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith(";"):
                continue
            if len(row) < 3:
                continue
            ch = row[1].strip()
            if len(ch) != 1:
                continue
            rhs = row[2].strip().replace(" ", "")
            d[ch] = list(rhs) if rhs else [ch]
    return d


def save_decomposition_json(decomp_map: Dict[str, List[str]], out_path: str) -> None:
    """
    Pour réduire la taille, on enregistre List[str] comme une chaîne.
    """
    compact = {k: "".join(v) for k, v in decomp_map.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False)
    print(f"Carte IDS sauvegardée : {out_path} (taille: {len(compact)} entrées)")


def load_decomposition_json(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        compact = json.load(f)
    return {k: list(v) for k, v in compact.items()}


# ==============================
# Normalizer personnalisé (runtime)
# ==============================
class MyNormalizer:
    """
    À l'intérieur du normalizer :
      1) NFKC
      2) Suppression des espaces
      3) Expansion IDS caractère par caractère (une seule fois, pas récursive)
    Remarque : pour compatibilité, on utilise un remplacement global via Regex.
    """
    def __init__(self, decomp_map: Dict[str, List[str]]):
        self.decomp = decomp_map

    def normalize(self, normalized: NormalizedString) -> NormalizedString:
        s = normalized.normalized  # str Python

        # 1) NFKC
        s = unicodedata.normalize("NFKC", s)

        # 2) Suppression des espaces
        s = "".join(ch for ch in s if not ch.isspace())

        # 3) Expansion IDS (une seule passe)
        out_chars: List[str] = []
        for c in s:
            if c in self.decomp:
                out_chars.append("".join(self.decomp[c]))
            else:
                out_chars.append(c)
        new_s = "".join(out_chars)

        # Remplacement global avec Regex (couvre tout, y compris retours à la ligne)
        normalized.replace(Regex(r"[\s\S]*"), new_s)
        return normalized


def build_runtime_custom_normalizer(decomp_map: Dict[str, List[str]]) -> normalizers.Normalizer:
    """
    Crée un normalizer runtime (non sérialisable) encapsulant MyNormalizer.
    """
    return normalizers.Sequence([
        normalizers.Normalizer.custom(MyNormalizer(decomp_map))
    ])


def build_serializable_normalizer() -> normalizers.Normalizer:
    """
    Crée un normalizer sérialisable à utiliser juste avant save():
      - NFKC
      - Suppression des espaces (\s+ -> "")
    (Pas d’expansion IDS ici car le Python custom n’est pas sérialisable.)
    """
    return normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\s+"), ""),
    ])


# ==============================
# Entraîner et sauvegarder le tokenizer (BPE)
# ==============================
def train_bpe_tokenizer(
    corpus_path: str,
    out_dir: str,
    decomp_path: str,
    vocab_size: int = 32000,
) -> Tuple[Tokenizer, str, str]:
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(f"Corpus introuvable : {corpus_path}")
    if not os.path.isfile(decomp_path):
        raise FileNotFoundError(f"Table IDS introuvable : {decomp_path}")

    os.makedirs(out_dir, exist_ok=True)

    # Lire et sauvegarder le mapping IDS pour une réutilisation facile
    decomp = load_decomposition_ids(decomp_path)
    ids_json_path = os.path.join(out_dir, "ids_map.json")
    save_decomposition_json(decomp, ids_json_path)

    # 1) Entraînement avec normalizer custom (runtime)
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = build_runtime_custom_normalizer(decomp)
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"[\s\S]"),
        behavior="isolated",
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"],
    )
    tokenizer.train(files=[corpus_path], trainer=trainer)

    # 2) Avant sauvegarde : remplacer par un normalizer sérialisable
    tokenizer.normalizer = build_serializable_normalizer()

    # Sauvegarde JSON brut
    raw_path = os.path.join(out_dir, "guwen_bpe_tokenizer.json")
    tokenizer.save(raw_path)
    print(f"Tokenizer brut sauvegardé : {raw_path}")

    # Sauvegarde version HuggingFace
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
    print(f"Tokenizer HuggingFace sauvegardé : {hf_dir}")

    # 3) Restaurer le normalizer custom en mémoire (utile si on enchaîne avec un test)
    tokenizer.normalizer = build_runtime_custom_normalizer(decomp)

    return tokenizer, raw_path, hf_dir


# ==============================
# Point d’entrée minimal (uniquement entraînement)
# ==============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=str, help="Chemin du corpus texte")
    parser.add_argument("--out_dir", required=True, type=str, help="Dossier de sortie pour le tokenizer")
    parser.add_argument("--decomp", required=True, type=str, help="Fichier IDS (TSV, ex. IDS-UCS-Basic.txt)")
    parser.add_argument("--vocab_size", type=int, default=32000, help="Taille du vocabulaire BPE")
    args = parser.parse_args()

    tok, raw_path, hf_dir = train_bpe_tokenizer(
        corpus_path=args.corpus,
        out_dir=args.out_dir,
        decomp_path=args.decomp,
        vocab_size=args.vocab_size,
    )

    # Petit test optionnel après entraînement (en mémoire, normalizer custom déjà rétabli)
    sample = "学而不思则罔"
    enc = tok.encode(sample)
    print("Exemple:", sample)
    print("Tokens:", enc.tokens)
    print("IDs:", enc.ids)


if __name__ == "__main__":
    main()
