import os
import random

input_file = '../dataset/daizhigev20/merged_daizhige.txt'
output_dir = "../dataset/daizhigev20"
os.makedirs(output_dir, exist_ok=True)

# Paramètres
train_ratio = 0.9
encoding = "utf-8"

# Lire toutes les lignes
with open(input_file, "r", encoding=encoding) as f:
    all_lines = [line.strip() for line in f if line.strip()]

# Mélanger
random.shuffle(all_lines)

# Séparer
split_index = int(len(all_lines) * train_ratio)
train_lines = all_lines[:split_index]
valid_lines = all_lines[split_index:]

# Sauvegarder
with open(os.path.join(output_dir, "train.txt"), "w", encoding=encoding) as f:
    for line in train_lines:
        f.write(line + "\n")

with open(os.path.join(output_dir, "valid.txt"), "w", encoding=encoding) as f:
    for line in valid_lines:
        f.write(line + "\n")

print(f"Terminé. Entraînement : {len(train_lines)} lignes, Validation : {len(valid_lines)} lignes.")