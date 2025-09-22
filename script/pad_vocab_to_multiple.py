"""
Script pour ajuster la taille du vocabulaire d’un tokenizer
afin qu’elle soit un multiple de 64 (ou d’un autre entier choisi).
On modifie uniquement le fichier tokenizer.json ; 
les fichiers special_tokens_map.json et tokenizer_config.json ne changent pas.

Exemples :
  python pad_vocab_to_multiple.py --tok_dir ../tokenizer/guwen_tokenizer_basique/hf_tokenizer
  python pad_vocab_to_multiple.py --tok_dir ... --multiple 64 --min_target 22528
  python pad_vocab_to_multiple.py --tok_dir ... --dry_run
"""

import argparse, json, os, shutil
from transformers import PreTrainedTokenizerFast

def next_multiple(n: int, k: int) -> int:
    """Calcule le plus petit multiple de k supérieur ou égal à n."""
    return ((n + k - 1) // k) * k

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok_dir", required=True, help="Dossier contenant tokenizer.json")
    ap.add_argument("--multiple", type=int, default=64, help="Multiplicité visée (par défaut 64)")
    ap.add_argument("--min_target", type=int, default=None,
                    help="Optionnel : taille minimale à atteindre avant d’arrondir au multiple")
    ap.add_argument("--prefix", default="[UNUSED_", help="Préfixe pour les tokens ajoutés")
    ap.add_argument("--dry_run", action="store_true", help="Afficher sans écrire les changements")
    ap.add_argument("--no_backup", action="store_true", help="Ne pas créer de sauvegarde .bak")
    args = ap.parse_args()

    tok_dir = os.path.abspath(args.tok_dir)
    tj = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.isfile(tj):
        raise FileNotFoundError(f"tokenizer.json non trouvé: {tj}")

    # Lecture du JSON original
    with open(tj, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab = data["model"]["vocab"]  # dictionnaire: token -> id
    # On réordonne pour être sûr que les IDs sont consécutifs
    items = sorted(vocab.items(), key=lambda kv: kv[1])
    vocab = {tok: i for i, (tok, _) in enumerate(items)}
    cur = len(vocab)

    # Calcul de la taille cible
    target = next_multiple(cur, args.multiple)
    if args.min_target is not None and target < args.min_target:
        target = next_multiple(args.min_target, args.multiple)

    print(f"Taille actuelle du vocabulaire = {cur}")
    print(f"Taille cible du vocabulaire   = {target} (multiple de {args.multiple})")

    if target == cur:
        print("Déjà aligné, aucune modification nécessaire.")
        return

    need = target - cur
    print(f"Nombre de tokens de remplissage à ajouter : {need}")

    # Ajout de tokens [UNUSED_x]
    existing = set(vocab.keys())
    i = 0
    added = 0
    while added < need:
        tok = f"{args.prefix}{i}]"
        if not tok.startswith("["):
            tok = "[" + tok
        if tok not in existing:
            vocab[tok] = len(vocab)
            existing.add(tok)
            added += 1
        i += 1

    # Mise à jour du JSON
    data["model"]["vocab"] = vocab

    if args.dry_run:
        print("Mode aperçu : aucun fichier n’a été écrit.")
        return

    if not args.no_backup:
        shutil.copy2(tj, tj + ".bak")
        print(f"Sauvegarde créée : {tj+'.bak'}")

    with open(tj, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"Modifications enregistrées dans : {tj}")

    # Vérification avec HF
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    print(f"Vérification : vocab_size HF = {tok.vocab_size}, len(tok) = {len(tok)}")
    if tok.vocab_size != target or len(tok) != target:
        print("Attention : taille incohérente, vérifier tokenizer.json.")
    else:
        print("Alignement réussi.")

if __name__ == "__main__":
    main()
