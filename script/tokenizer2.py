import argparse
import os
import csv
import re
from typing import Dict, Set, List
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, Regex
from transformers import PreTrainedTokenizerFast

# ========= Charger le tableau de correspondance des variantes =========
def load_variant_mapping(path: str) -> Dict[str, Set[str]]:
    """
    Lire un fichier TSV/CSV et retourner {canonique: {variante1, variante2, ...}}
    Deux formats pris en charge :
      1) Chaque ligne contient deux colonnes : variante, canonique
      2) Chaque ligne contient plusieurs colonnes : canonique, variante1, variante2, ...
    """
    mapping: Dict[str, Set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;")
        reader = csv.reader(f, dialect)
        for row in reader:
            if not row:
                continue
            row = [col.strip() for col in row if col.strip()]
            if not row or row[0].startswith("#"):
                continue
            if len(row) == 2:  # variante, canonique
                variant, canonical = row
                if len(variant) == 1 and len(canonical) == 1:
                    mapping.setdefault(canonical, set()).add(variant)
            elif len(row) > 2:  # canonique, variantes...
                canonical = row[0]
                if len(canonical) != 1:
                    continue
                for variant in row[1:]:
                    if len(variant) == 1:
                        mapping.setdefault(canonical, set()).add(variant)

    # Supprimer la redondance
    for c in list(mapping.keys()):
        if c in mapping[c]:
            mapping[c].discard(c)
        if not mapping[c]:
            mapping.pop(c, None)
    return mapping


def build_variant_normalizer_rules(mapping: Dict[str, Set[str]]) -> List[normalizers.Normalizer]:
    rules: List[normalizers.Normalizer] = []
    for canonical, variants in mapping.items():
        if not variants:
            continue
        cls = "[" + "".join(re.escape(ch) for ch in sorted(variants)) + "]"
        rules.append(normalizers.Replace(Regex(cls), canonical))
    return rules


# ========= Normaliseur =========
def build_guwen_normalizer(variant_map_path: str = None) -> normalizers.Normalizer:
    seq: List[normalizers.Normalizer] = [normalizers.NFKC()]

    GROUPS = [
        ['。', '．', '.'],
        ['，', ',', '﹐'],
        ['、', '﹑'],
        ['：', ':', '﹕', '∶'],
        ['；', ';', '﹔'],
        ['？', '?', '﹖'],
        ['！', '!', '﹗'],
        ['「', '『', '“', '＂', '‘', '＇', '"', "'"],
        ['」', '』', '”', '’'],
        ['（', '(', '︵'],
        ['）', ')', '︶'],
        ['《', '〈'],
        ['》', '〉'],
        ['【', '〖', '［', '[', '﹝'],
        ['】', '〗', '］', ']', '﹞'],
        ['〔', '︻', '﹃'],
        ['〕', '︼', '﹄'],
        ['—', '－', '―', '─'],
        ['…', '‥', '︰'],
        ['·', '‧', '•'],
        ['/', '／'],
        ['\\', '＼'],
        ['|', '｜'],
        ['=', '＝'],
        ['+', '＋'],
        ['-', '－'],
        ['%', '％'],
        ['#', '＃'],
        ['@', '＠'],
    ]
    DROP = {
        '○', '●', '◎', '☆', '★', '◇', '◆', '△', '▲', '▽', '▼',
        '□', '■', '▢', '▃', '▅', '▆', '▄', '█',
        '※', '№', '〓', '�',
        '│', '┃', '━', '─', '┌', '┐', '└', '┘', '┼', '┬', '┴', '┤', '┥',
        '┱', '┲', '┳', '┵', '┶', '┷', '┸', '┹', '╂', '║',
    }

    # Normalisation de la ponctuation
    for group in GROUPS:
        tgt = group[0]
        if len(group) > 1:
            cls = "[" + "".join(re.escape(ch) for ch in group[1:]) + "]"
            seq.append(normalizers.Replace(Regex(cls), tgt))

    # Normalisation des variantes
    if variant_map_path:
        vm = load_variant_mapping(variant_map_path)
        seq.extend(build_variant_normalizer_rules(vm))

    # Suppression des symboles décoratifs
    if DROP:
        cls_drop = "[" + "".join(re.escape(ch) for ch in sorted(DROP)) + "]"
        seq.append(normalizers.Replace(Regex(cls_drop), ""))

    # Suppression des espaces
    seq.append(normalizers.Replace(Regex(r"\s+"), ""))

    return normalizers.Sequence(seq)


# ========= Entraîner le tokenizer =========
def train_tokenizer(corpus_path: str, out_dir: str, variant_map: str = None):
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(f"Corpus introuvable : {corpus_path}")
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.normalizer = build_guwen_normalizer(variant_map)

    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"[\s\S]"),
        behavior="isolated",
    )

    trainer = trainers.WordLevelTrainer(
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )
    tokenizer.train([corpus_path], trainer)

    raw_json = os.path.join(out_dir, "guwen_char_tokenizer.json")
    tokenizer.save(raw_json)
    print(f"Tokenizer brut sauvegardé : {raw_json}")

    hf_dir = os.path.join(out_dir, "hf_tokenizer")
    os.makedirs(hf_dir, exist_ok=True)
    fast = PreTrainedTokenizerFast(tokenizer_file=raw_json)
    fast.add_special_tokens({
        "unk_token": "[UNK]",
        "pad_token": "[PAD]",
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "mask_token": "[MASK]",
    })
    fast.save_pretrained(hf_dir)
    print(f"Dossier HF tokenizer sauvegardé : {hf_dir}")

    # Test
    test = "“學而﹔時習之” 【孔子】（《論語》）…︵\n爲/於/雲/陰/陽/龜"
    print("Entrée de test :", test.strip())
    ids = fast.encode(test, add_special_tokens=True)
    tokens = fast.convert_ids_to_tokens(ids)
    print("Tokens :", tokens)


# ========= Fonction principale =========
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="Chemin du corpus d'entraînement")
    ap.add_argument("--out_dir", required=True, help="Répertoire de sortie")
    ap.add_argument("--variants", default=None, help="Table de correspondance des variantes (TSV/CSV)")
    args = ap.parse_args()
    train_tokenizer(args.corpus, args.out_dir, args.variants)
