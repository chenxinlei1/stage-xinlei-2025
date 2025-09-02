# decompose_corpus_fast_min.py
# 用法：
#   python -u decompose_corpus_fast_min.py \
#     --input ../dataset/daizhigev20/merged_daizhige.txt \
#     --variants ../dataset/variants.tsv \
#     --decomp ../dataset/cjkvi-ids/decomposition.tsv \
#     --output ../dataset/daizhigev20/merged_daizhige.decomp.txt

import argparse, csv, os, re, unicodedata
from tqdm.auto import tqdm

IDS_OPS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")
_re_ws = re.compile(r"\s+")

def load_variant_table(path):
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if len(row) >= 2 and len(row[0]) == 1 and len(row[1]) == 1:
                v, c = row[0], row[1]
                if v != c:
                    m[v] = c
    return m

def build_translate_table(variant_map):
    return str.maketrans(variant_map)

def load_decomposition(path):
    d = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            ch = row[0].strip()
            if len(ch) != 1 or len(row) < 2:
                continue
            rhs = row[1].strip()
            parts = rhs.split() if " " in rhs else list(rhs)
            parts = [p for p in parts if p not in IDS_OPS]
            d[ch] = parts if parts else [ch]
    return d

def fast_normalize(s, translate_table):
    s = unicodedata.normalize("NFKC", s)
    s = _re_ws.sub("", s)
    return s.translate(translate_table) if translate_table else s

def decompose_line(s, decomp):
    out = []
    append = out.append
    for c in s:
        parts = decomp.get(c)
        if parts:
            out.extend(parts)
        else:
            append(c)
        append(" ")
    return " ".join(p for p in out if p.strip())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--decomp", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    variants = load_variant_table(args.variants)
    decomp = load_decomposition(args.decomp)
    table = build_translate_table(variants)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    try:
        in_size = os.path.getsize(args.input)
    except Exception:
        in_size = None

    with open(args.input, "r", encoding="utf-8") as fin, \
        open(args.output, "w", encoding="utf-8") as fout:
        pbar = tqdm(total=in_size, unit="B", unit_scale=True,
                    desc="Decompose", dynamic_ncols=True)

        bytes_read = 0
        for line in fin:
            s = fast_normalize(line, table)
            if s:
                fout.write(decompose_line(s, decomp))
            fout.write("\n")

            inc = len(line.encode("utf-8", "ignore"))
            bytes_read += inc
            pbar.update(inc)

        pbar.close()


if __name__ == "__main__":
    main()
