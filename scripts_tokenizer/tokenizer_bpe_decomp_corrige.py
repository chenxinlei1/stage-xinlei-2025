import os
import argparse
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
from transformers import PreTrainedTokenizerFast


def load_ids_dict(path):
    ids_map = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ch, expr = line.rstrip("\n").split("\t")
            ids_map[ch] = expr
    return ids_map


def build_ids_normalizer(ids_map, batch_size=2000):
    sequences = []
    batch = []

    for ch, expr in ids_map.items():
        if expr != ch:
            spaced = " ".join(list(expr))
            batch.append(normalizers.Replace(ch, spaced))

            if len(batch) >= batch_size:
                sequences.append(normalizers.Sequence(batch))
                batch = []

    if batch:
        sequences.append(normalizers.Sequence(batch))

    if len(sequences) == 1:
        return sequences[0]

    return normalizers.Sequence(sequences)


def train_ids_bpe(corpus_path, ids_file, out_dir, vocab_size=32000, max_lines=None):

    ids_map = load_ids_dict(ids_file)
    print(f"[INFO] IDS entries loaded: {len(ids_map)}")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))

    print("[INFO] Building IDS Normalizer…")
    ids_normalizer = build_ids_normalizer(ids_map, batch_size=2000)
    tokenizer.normalizer = ids_normalizer
    print("[INFO] IDS Normalizer ready.")

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    IDS_OPERATORS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
    special_tokens = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"] + list(IDS_OPERATORS)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )

    def corpus_iter():
        n = 0
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                yield line.strip()
                n += 1
                if max_lines and n >= max_lines:
                    break

    print("[INFO] Training IDS-BPE tokenizer…")
    tokenizer.train_from_iterator(corpus_iter(), trainer)
    print("[INFO] Training complete!")

    os.makedirs(out_dir, exist_ok=True)
    tok_json = os.path.join(out_dir, "ids_bpe_tokenizer.json")
    tokenizer.save(tok_json)
    print("[INFO] Saved tokenizer to:", tok_json)

    hf_dir = os.path.join(out_dir, "hf_tokenizer")
    os.makedirs(hf_dir, exist_ok=True)
    hf_tok = PreTrainedTokenizerFast(tokenizer_file=tok_json)
    hf_tok.save_pretrained(hf_dir)
    print("[INFO] Saved HF tokenizer to:", hf_dir)

    with open(os.path.join(out_dir, "ids_map.json"), "w", encoding="utf-8") as f:
        json.dump(ids_map, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--ids_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--max_lines", type=int, default=None)

    args = parser.parse_args()

    train_ids_bpe(
        corpus_path=args.corpus,
        ids_file=args.ids_file,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        max_lines=args.max_lines,
    )
