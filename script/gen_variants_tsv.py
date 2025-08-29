# gen_variants_tsv.py
# Usage :
#   python gen_variants_tsv.py --unihan ../dataset/Unihan/Unihan_Variants.txt --out ../dataset/variants.tsv

import argparse, re, os, sys
from collections import defaultdict
from opencc import OpenCC

def parse_unihan_variants(path):
    """
    Analyse le fichier Unihan_Variants.txt et retourne un dictionnaire : caractère_base -> ensemble(caractères_variants)
    Traite les champs comme kSimplifiedVariant / kTraditionalVariant / kZVariant, etc.
    Supprime également les annotations du type U+4E00<kMatthews>.
    """
    m = defaultdict(set)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    pat_cp = re.compile(r"U\+([0-9A-F]{4,6})")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            src_u, field, vals = parts[0], parts[1], parts[2]
            if not field.endswith("Variant"):
                continue
            m_src = pat_cp.fullmatch(src_u)
            if not m_src:
                continue
            src_char = chr(int(m_src.group(1), 16))
            cps = [chr(int(h,16)) for h in pat_cp.findall(vals)]
            for v in cps:
                if v != src_char:
                    m[src_char].add(v)
                    m[v].add(src_char)  # Considérer comme variantes mutuelles
    return m

def build_mapping(unihan_map, prefer="simplified"):
    cc = OpenCC("t2s")
    # Construire d’abord les composantes connexes (même groupe de variantes)
    # Simple union-find / DFS
    visited = set()
    groups = []
    for ch in list(unihan_map.keys()):
        if ch in visited:
            continue
        stack = [ch]
        comp = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp.add(u)
            for v in unihan_map.get(u, []):
                if v not in visited:
                    stack.append(v)
        groups.append(comp)

    mapping = {}
    for comp in groups:
        comp = list(comp)
        t2s = {c: cc.convert(c) for c in comp}
        simpls = {t2s[c] for c in comp if t2s[c] != c}
        canonical = None
        if prefer == "simplified" and simpls:
            canonical = sorted(simpls)[0]
        else:
            canonical = sorted(comp)[0]

        for c in comp:
            if c == canonical:
                continue
            mapping[c] = canonical

    all_chars = set(unihan_map.keys())
    for c in list(all_chars):
        s = OpenCC("t2s").convert(c)
        if s != c and c not in mapping:
            mapping[c] = s

    return mapping

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unihan", required=True, help="Chemin vers Unihan_Variants.txt")
    ap.add_argument("--out", required=True, help="Chemin de sortie (TSV)")
    args = ap.parse_args()

    unihan_map = parse_unihan_variants(args.unihan)
    mapping = build_mapping(unihan_map, prefer="simplified")

    with open(args.out, "w", encoding="utf-8") as w:
        for v, c in sorted(mapping.items()):
            if len(v) != 1 or len(c) != 1:
                continue
            w.write(f"{v}\t{c}\n")

    print(f"{len(mapping)} correspondances sauvegardées dans {args.out}")

if __name__ == "__main__":
    main()
