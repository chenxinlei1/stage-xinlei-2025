# scripts/test_model.py
import os
import sys
import argparse
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

# Faire en sorte que Python considère la racine du dépôt (qui contient src/) comme un package de haut niveau
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path.insert(0, PROJECT_ROOT)

from src.mosaic_bert import create_mosaic_bert_mlm

# Configuration du modèle provenant d’un fichier YAML
CFG = dict(
    normalization="layernorm",
    hidden_act="gelu",
    position_embed="alibi",
    mlp="residual_glu",
    vocab_size=26563,
    hidden_size=256,
    intermediate_size=1024,
    num_attention_heads=4,
    num_hidden_layers=4,
    max_position_embeddings=256,
)

def build_model(tokenizer_path: str):
    """Compatible avec deux signatures courantes"""
    try:
        return create_mosaic_bert_mlm(
            pretrained_model_name=None,
            tokenizer_name=tokenizer_path,
            model_config=CFG,
        )
    except TypeError:
        return create_mosaic_bert_mlm(tokenizer_name=tokenizer_path, **CFG)

def extract_logits(out):
    if isinstance(out, dict):
        if "logits" in out:
            return out["logits"]
        for k in ("prediction_scores", "lm_logits"):
            if k in out:
                return out[k]
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (list, tuple)) and len(out) > 0:
        return out[0]
    raise RuntimeError("Impossible de trouver les logits dans la sortie du modèle")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--text", default="学而时习之，不亦说乎？")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else \
             ("cpu" if args.device == "cpu" else ("cuda" if args.device == "cuda" else "cpu"))

    # 1) Construire le modèle et charger les poids
    model = build_model(args.tokenizer)
    model.to("cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = ckpt.get("state", {}).get("model", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)
    model.eval()
    model.to(device)

    # 2) Tokenizer + test de santé avec une passe avant
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    inputs = tok(args.text, return_tensors="pt", max_length=64, truncation=True)
    batch = {"input_ids": inputs["input_ids"].to(device)}
    if "attention_mask" in inputs:
        batch["attention_mask"] = inputs["attention_mask"].to(device)

    with torch.no_grad():
        try:
            out = model(batch)  # Composer HuggingFaceModel : argument positionnel = batch
        except TypeError:
            out = model(**batch)  # Solution de repli

    logits = extract_logits(out)
    print("Logits shape:", tuple(logits.shape))
    print("Sample value (first token, first 5 vocab logits):", logits[0, 0, :5].detach().cpu())

    # Essayer également le modèle HF sous-jacent (si disponible)
    hf_model = getattr(model, "model", None) or getattr(model, "module", None)
    if hf_model is not None:
        with torch.no_grad():
            out2 = hf_model(**batch)
            logits2 = extract_logits(out2)
            print("HF underlying logits shape:", tuple(logits2.shape))

    # 3) === Test [MASK] : voir les prédictions Top-K à la position masquée ===
    mask_token = tok.mask_token
    if mask_token is None:
        print("Test [MASK] ignoré : le tokenizer courant n’a pas de mask_token.")
        return

    masked_text = f"学而{mask_token}习之，不亦说乎？"
    inputs2 = tok(masked_text, return_tensors="pt", max_length=64, truncation=True)
    inputs2 = {k: v.to(device) for k, v in inputs2.items()}

    with torch.no_grad():
        if hf_model is not None:
            out_mask = hf_model(**inputs2)   # Signature HF : supporte **kwargs
        else:
            try:
                out_mask = model(inputs2)    # Wrapper Composer : argument positionnel = dict
            except TypeError:
                out_mask = model(**inputs2)  # Solution de repli

    logits_mask = extract_logits(out_mask)

    pos = (inputs2["input_ids"] == tok.mask_token_id).nonzero(as_tuple=True)
    if len(pos[1]) == 0:
        print("Échec du test [MASK] : aucun mask_token trouvé dans l’entrée.")
        return
    mask_pos = pos[1][0].item()

    probs = F.softmax(logits_mask[0, mask_pos], dim=-1)
    topk = torch.topk(probs, k=10)
    ids = topk.indices.tolist()
    toks = tok.convert_ids_to_tokens(ids)

    print(f"Texte de test [MASK] : {masked_text}")
    print("Top-10 predictions:", toks)
    print("Probs:", [float(v) for v in topk.values])

if __name__ == "__main__":
    main()
