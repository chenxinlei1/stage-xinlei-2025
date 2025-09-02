# convert_ids_to_tsv.py
# Utilisation: 
#   python convert_ids_to_tsv.py --input ids.txt --output decomposition.tsv

import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Fichier ids.txt original")
    ap.add_argument("--output", required=True, help="Fichier de sortie decomposition.tsv")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as fin, \
         open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            _, char, ids = parts[0], parts[1], parts[2]
            # Supprimer les annotations entre crochets [G], [TJK], etc. dans IDS
            ids_clean = "".join(c for c in ids if c not in "[]0123456789GTJKV")
            ids_tokens = [c for c in ids_clean if c not in "⿰⿱⿲⿳⿵⿻⿹⿺⿴⿶⿸⿷"]
            fout.write(f"{char}\t{' '.join(ids_tokens)}\n")

if __name__ == "__main__":
    main()
