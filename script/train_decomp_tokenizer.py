# train_decomp_tokenizer.py
#   python train_decomp_tokenizer.py \
#     --corpus ../dataset/daizhigev20/merged_daizhige_decomp.txt \
#     --out_dir ../tokenizer/guwen_decomp_bpe \
#     --vocab_size 80000 \
#     --min_freq 2

import os, argparse
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vocab_size", type=int, default=80000)
    ap.add_argument("--min_freq", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_freq,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )
    tok.train([args.corpus], trainer)

    raw_json = os.path.join(args.out_dir, "guwen_decomp_bpe.json")
    tok.save(raw_json)
    print(f"Saved tokenizer: {raw_json}")

    hf_dir = os.path.join(args.out_dir, "hf_tokenizer")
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
    print(f"Saved HF dir: {hf_dir}")

if __name__ == "__main__":
    main()
