import os
import argparse
from streaming import MDSWriter

def convert_txt_to_mds(input_path: str, output_dir: str, compression: str = None):
    os.makedirs(output_dir, exist_ok=True)
    columns = {"text": "str"}

    with MDSWriter(out=output_dir, columns=columns, compression=compression) as out:
        with open(input_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    out.write({"text": line})
                if i % 10000 == 0 and i > 0:
                    print(f"Processed {i} lines...")

    print(f"MDS dataset written to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a .txt file to MosaicML MDS format.")
    parser.add_argument("--input", type=str, required=True, help="Path to input .txt file (one sample per line).")
    parser.add_argument("--output", type=str, required=True, help="Path to output MDS directory.")
    parser.add_argument("--compression", type=str, default=None, choices=[None, "zstd", "gzip"], help="Compression type (optional).")
    args = parser.parse_args()

    convert_txt_to_mds(args.input, args.output, args.compression)