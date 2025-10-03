"""
Exemple :
python tokenizer_variants.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.txt \
  --out_dir ../tokenizer/guwen_tokenizer_variants \
  --variants ../dataset/variants.tsv \
  --vocab_size 32000 \
  --min_freq 2 \
  --chunk_mb 8 \
  --export_top 5000
"""

import argparse
import os
import unicodedata
from typing import Dict, Set, List
from collections import Counter

import polars as pl
from tokenizers import Tokenizer, models, Regex, NormalizedString, pre_tokenizers
from tokenizers import normalizers  # utilisé pour Normalizer.custom
from transformers import PreTrainedTokenizerFast

# Constantes globales
CHUNK_BYTES = 1 * 1024 * 1024  # Par défaut 1 Mo, sera écrasé par --chunk_mb dans main()

# Groupes de ponctuation/symboles : chaque groupe utilise le premier caractère comme forme canonique
GROUPS = [
    ['。','．','.'],['，',',','﹐'],['、','﹑'],['：',':','﹕','∶'],
    ['；',';','﹔'],['？','?','﹖'],['！','!','﹗'],
    ['「','『','“','＂','‘','＇','"',"'"],['」','』','”','’'],
    ['（','(','︵'],['）',')','︶'],['《','〈'],['》','〉'],
    ['【','〖','［','[','﹝'],['】','〗','］',']','﹞'],
    ['〔','︻','﹃'],['〕','︼','﹄'],['—','－','―','─'],
    ['…','‥','︰'],['·','‧','•'],['/','／'],['\\','＼'],
    ['|','｜'],['=','＝'],['+','＋'],['-','－'],['%','％'],['#','＃'],['@','＠'],
]

# Ensemble de caractères à éliminer directement
DROP = {'○','●','◎','☆','★','◇','◆','△','▲','▽','▼','□','■','▢','▃','▅','▆','▄','█',
        '※','№','〓','�','│','┃','━','─','┌','┐','└','┘','┼','┬','┴','┤','┥',
        '┱','┲','┳','┵','┶','┷','┸','┹','╂','║'}

# Table des variantes (lecture avec Polars)

def load_variant_mapping(path: str | None) -> Dict[str, Set[str]] | None:
    """Charger le mapping variante→caractère canonique ; supporte TSV/CSV ; 
       deux formats possibles :
       1) variante, canonique  
       2) canonique, variante1, variante2, ...  
       Retourne None si path est None."""
    if not path:
        return None

    def process_two_col(df, mapping):
        df = df.with_columns([
            pl.col(df.columns[0]).cast(pl.Utf8).str.strip_chars().alias("variant"),
            pl.col(df.columns[1]).cast(pl.Utf8).str.strip_chars().alias("canonical"),
        ]).select("canonical", "variant")
        for c, v in df.iter_rows():
            if len(c) == 1 and len(v) == 1 and c != v:
                mapping.setdefault(c, set()).add(v)

    def process_multi_col(df, mapping):
        cols = [f"c{i}" for i in range(df.width)]
        df.columns = cols
        df = df.with_columns([pl.all().cast(pl.Utf8).str.strip_chars()])
        canon = "c0"
        melted = (df.melt(id_vars=[canon], value_vars=cols[1:], value_name="variant")
                    .select(pl.col(canon).alias("canonical"), pl.col("variant"))
                    .drop_nulls()
                    .filter(
                        (pl.col("canonical").str.len_chars()==1) &
                        (pl.col("variant").str.len_chars()==1) &
                        (pl.col("canonical") != pl.col("variant"))
                    ))
        for c, v in melted.iter_rows():
            mapping.setdefault(c, set()).add(v)

    mapping: Dict[str, Set[str]] = {}
    sep = "\t" if str(path).endswith(".tsv") else ","
    df = pl.read_csv(path, separator=sep, has_header=False, infer_schema_length=0)
    if df.width == 2:
        process_two_col(df, mapping)
    else:
        process_multi_col(df, mapping)

    for c in list(mapping.keys()):
        mapping[c].discard(c)
        if not mapping[c]:
            mapping.pop(c, None)
    return mapping

# Normalizer personnalisé (essentiel : non sérialisable)

class MyNormalizer:
    """
    Logique de normalisation :
      - NFKC
      - Regroupement des ponctuations/symboles (GROUPS)
      - Variantes → forme canonique (fichier variants)
      - Élimination des caractères dans DROP
      - Suppression de tous les espaces
    """
    def __init__(self,
                 variant_map: Dict[str, Set[str]] | None,
                 groups: List[List[str]],
                 drop_set: Set[str]):
        v2c: Dict[str, str] = {}
        if variant_map:
            for canonical, variants in variant_map.items():
                for v in variants:
                    if v != canonical and len(v) == 1 and len(canonical) == 1:
                        v2c[v] = canonical
        for group in groups:
            if not group:
                continue
            tgt = group[0]
            for v in group[1:]:
                if len(v) == 1:
                    v2c[v] = tgt
        self.v2c = v2c
        self.drop = set(drop_set)

    def normalize(self, ns: NormalizedString) -> NormalizedString:
        s = ns.normalized
        s = unicodedata.normalize("NFKC", s)
        out_chars: List[str] = []
        for ch in s:
            if ch.isspace() or ch in self.drop:
                continue
            out_chars.append(self.v2c.get(ch, ch))
        new_s = "".join(out_chars)
        ns.replace(Regex(r"[\s\S]*"), new_s)
        return ns

def build_runtime_normalizer(variants_path: str | None):
    vm = load_variant_mapping(variants_path)
    return normalizers.Normalizer.custom(MyNormalizer(vm, GROUPS, DROP))

def build_serializable_normalizer():
    """Seulement NFKC + suppression des espaces ; sérialisable, utilisé avant save()."""
    return normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\s+"), ""),
    ])

def count_chars_in_file(file_path: str, runtime_norm) -> Counter:
    cnt = Counter()
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), ""):
            if not chunk:
                break
            text = runtime_norm.normalize_str(chunk)
            cnt.update(text)
    cnt.pop("", None)
    return cnt

# Construction du tokenizer

def build_wordlevel_from_counts(counts: Counter,
                                special_tokens: List[str],
                                vocab_size: int | None = None,
                                min_freq: int = 1) -> Tokenizer:
    items = [(ch, c) for ch, c in counts.items() if c >= min_freq and len(ch) == 1]
    items.sort(key=lambda x: (-x[1], x[0]))
    specials = list(special_tokens)
    if vocab_size is not None:
        keep = max(0, vocab_size - len(specials))
        items = items[:keep]
    vocab = {tok: i for i, tok in enumerate(specials)}
    offset = len(vocab)
    for i, (ch, _) in enumerate(items):
        vocab[ch] = offset + i
    model = models.WordLevel(vocab=vocab, unk_token=specials[0])
    return Tokenizer(model)

# exporter les caractères les plus fréquents

def export_top_chars(counts: Counter, out_csv: str, topn: int = 2000):
    df = pl.DataFrame({
        "char": list(counts.keys()),
        "freq": list(counts.values())
    }).with_columns([
        pl.col("freq").cast(pl.Int64)
    ]).sort(by=["freq", "char"], descending=[True, False]).head(topn)
    df.write_csv(out_csv)
    print(f"Top-{topn} caractères fréquents exportés : {out_csv}")

def train_tokenizer_single_file(corpus_file: str,
                                out_dir: str,
                                variants: str | None = None,
                                vocab_size: int | None = None,
                                min_freq: int = 1,
                                export_top: int = 0):
    if not os.path.isfile(corpus_file):
        raise FileNotFoundError(f"Fichier corpus introuvable : {corpus_file}")
    os.makedirs(out_dir, exist_ok=True)

    runtime_norm = build_runtime_normalizer(variants)

    counts = count_chars_in_file(corpus_file, runtime_norm)
    total_chars = sum(counts.values())
    print(f"Statistiques terminées : nombre de caractères distincts={len(counts)}, nombre total de caractères={total_chars:,}")

    if export_top > 0:
        export_top_chars(counts, os.path.join(out_dir, f"top_{export_top}_chars.csv"), topn=export_top)

    special_tokens = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    tokenizer = build_wordlevel_from_counts(counts, special_tokens,
                                            vocab_size=vocab_size, min_freq=min_freq)

    tokenizer.normalizer = runtime_norm

    serializable_norm = build_serializable_normalizer()
    tokenizer.normalizer = serializable_norm

    raw_json = os.path.join(out_dir, "guwen_char_tokenizer.json")
    tokenizer.save(raw_json)
    print(f"Tokenizer JSON enregistré : {raw_json}")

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
    print(f"Dossier HuggingFace enregistré : {hf_dir}")

    tokenizer.normalizer = runtime_norm

    fast = PreTrainedTokenizerFast.from_pretrained(hf_dir)
    fast.backend_tokenizer.normalizer = runtime_norm
    fast.backend_tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")

    # Test
    test = "“學而﹔時習之” 【孔子】（《論語》）…︵\n爲/於/雲/陰/陽/龜"
    ids = fast.encode(test, add_special_tokens=True)
    print("测试 tokens：", fast.convert_ids_to_tokens(ids))

# CLI

def main():
    global CHUNK_BYTES
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="Corpus : chemin d’un seul fichier texte")
    ap.add_argument("--out_dir", required=True, help="Répertoire de sortie")
    ap.add_argument("--variants", default=None, help="Fichier de mapping variantes/canoniques (TSV/CSV) ; optionnel")
    ap.add_argument("--vocab_size", type=int, default=None, help="(Optionnel) Taille maximale du vocabulaire, ex. 32000")
    ap.add_argument("--min_freq", type=int, default=1, help="(Optionnel) Fréquence minimale d’inclusion")
    ap.add_argument("--export_top", type=int, default=0, help="Exporter les N caractères les plus fréquents en CSV (0=pas d’export)")
    ap.add_argument("--chunk_mb", type=int, default=8, help="Taille du bloc de lecture en Mo")
    args = ap.parse_args()


    CHUNK_BYTES = max(1, args.chunk_mb) * 1024 * 1024  # Minimum 1 Mo
    print(f"[Info] CHUNK_BYTES = {CHUNK_BYTES//(1024*1024)} MB")

    train_tokenizer_single_file(
        corpus_file=args.corpus,
        out_dir=args.out_dir,
        variants=args.variants,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        export_top=args.export_top
    )

if __name__ == "__main__":
    main()
