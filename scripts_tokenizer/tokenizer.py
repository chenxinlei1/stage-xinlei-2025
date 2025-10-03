"""
Entraîner un tokenizer BPE pour le chinois classique.
Usage:
    python3 tokenizer.py \
        --corpus ../dataset/daizhigev20/daizhige_corpus.txt \
        --out_dir ../tokenizer/guwen_tokenizer_bpe_space \
        --vocab_size 80000 --min_freq 2 \
        --use_opencc --use_unihan --unihan_file ../dataset/Unihan/Unihan_Variants.txt
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Optional, Set

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.normalizers import Sequence
from transformers import PreTrainedTokenizerFast

try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover
    OpenCC = None  # type: ignore


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
UNI_FIELDS = {
    "kTraditionalVariant",
    "kSimplifiedVariant",
    "kZVariant",
    "kCompatibilityVariant",
    "kSemanticVariant",
}


def add_spaces_between_chars(src: Path, dst: Path) -> None:
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if line:
                spaced = " ".join(list(line))
                fout.write(spaced + "\n")
            else:
                fout.write("\n")


def preprocess_corpora(corpus_files: Iterable[Path], spaced_dir: Path) -> List[Path]:
    spaced_dir.mkdir(parents=True, exist_ok=True)
    out_files: List[Path] = []
    for fp in corpus_files:
        dst = spaced_dir / f"{fp.stem}_spaced.txt"
        add_spaces_between_chars(fp, dst)
        out_files.append(dst)
    return out_files


def collect_chars(spaced_files: Iterable[Path]) -> Set[str]:
    chars: Set[str] = set()
    for fp in spaced_files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                for ch in line.strip().split(" "):
                    if ch:
                        chars.add(ch)
    return chars


def add_opencc_variants(chars: Set[str]) -> Set[str]:
    if OpenCC is None:
        print("opencc non installé, extension simplifiée/traditionnelle ignorée.")
        return chars
    cc_s2t = OpenCC("s2t")
    cc_t2s = OpenCC("t2s")
    out = set(chars)
    for ch in list(chars):
        out.update(cc_s2t.convert(ch))
        out.update(cc_t2s.convert(ch))
    return out


def add_unihan_variants(chars: Set[str], unihan_path: Path) -> Set[str]:
    if not unihan_path.exists():
        print(f"Fichier Unihan introuvable : {unihan_path}")
        return chars
    pat = re.compile(r"U\+[0-9A-F]{4,6}")
    out = set(chars)
    with unihan_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                code, field, values = line.split("\t")
            except ValueError:
                continue
            if field not in UNI_FIELDS:
                continue
            src = chr(int(code[2:], 16))
            out.add(src)
            for dst in pat.findall(values):
                out.add(chr(int(dst[2:], 16)))
    return out


def train_bpe_tokenizer(
    spaced_files: Iterable[Path],
    vocab_size: int,
    min_freq: int,
    tokenizer_json: Path,
    initial_alphabet: Optional[Set[str]] = None,
) -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.normalizer = Sequence([])
    tok.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_freq,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=sorted(initial_alphabet) if initial_alphabet else None,
    )
    tok.train([str(p) for p in spaced_files], trainer)

    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", tok.token_to_id("[CLS]")),
            ("[SEP]", tok.token_to_id("[SEP]")),
        ],
    )

    tok.save(str(tokenizer_json))
    print(f"Tokenizer sauvegardé dans {tokenizer_json}")
    return tok


def save_hf_tokenizer(tokenizer_json: Path, save_dir: Path) -> PreTrainedTokenizerFast:
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    hf_tok.save_pretrained(str(save_dir))
    print(f"Tokenizer HF sauvegardé dans {save_dir}")
    return hf_tok



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîner un tokenizer BPE pour le chinois classique."
    )
    parser.add_argument("--corpus", nargs="+", type=Path, required=True,
                        help="Chemins des fichiers de corpus bruts (un ou plusieurs).")
    parser.add_argument("--out_dir", type=Path, required=True, help="Répertoire de sortie.")
    parser.add_argument("--vocab_size", type=int, default=80000, help="Taille du vocabulaire BPE.")
    parser.add_argument("--min_freq", type=int, default=2, help="Fréquence minimale pour les merges BPE.")
    parser.add_argument("--use_opencc", action="store_true",
                        help="Utiliser OpenCC pour ajouter les variantes simplifié/traditionnel.")
    parser.add_argument("--use_unihan", action="store_true", help="Utiliser les variantes UniHan.")
    parser.add_argument("--unihan_file", type=Path, default=None, help="Chemin vers Unihan_Variants.txt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Prétraitement
    print("Prétraitement du corpus : insertion d'espaces entre caractères...")
    spaced_dir = args.out_dir / "spaced_corpus"
    spaced_files = preprocess_corpora(args.corpus, spaced_dir)
    print(f"Terminé, {len(spaced_files)} fichier(s) généré(s)")

    # 2. Collecte & extension
    print("Collecte des caractères et extensions éventuelles...")
    initial_alphabet = collect_chars(spaced_files)
    print("Jeu de caractères de base :", len(initial_alphabet))

    if args.use_opencc:
        initial_alphabet = add_opencc_variants(initial_alphabet)
        print("Après OpenCC :", len(initial_alphabet))

    if args.use_unihan and args.unihan_file is not None:
        initial_alphabet = add_unihan_variants(initial_alphabet, args.unihan_file)
        print("Après UniHan :", len(initial_alphabet))

    # 3. Entraînement
    print("Entraînement du tokenizer BPE...")
    tokenizer_json = args.out_dir / "bpe_tokenizer.json"
    _ = train_bpe_tokenizer(
        spaced_files,
        args.vocab_size,
        args.min_freq,
        tokenizer_json,
        initial_alphabet=initial_alphabet,
    )

    # 4. Sauvegarde HF
    print("Sauvegarde du tokenizer HF...")
    hf_dir = args.out_dir / "hf_tokenizer"
    save_hf_tokenizer(tokenizer_json, hf_dir)


if __name__ == "__main__":
    main()