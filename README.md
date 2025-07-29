# stage-xinlei-2025

## Guide d'utilisation
- Tokenizer
- Modern BERT

### 1. Téléchargement et préparation du corpus

1.1 Corpus utilisé
- Source : https://github.com/garychowcmu/daizhigev20
- Télécharger tous les fichiers .txt du dépôt.

1.2 Fusion des fichiers .txt

Utiliser le script `merge_txts.py` pour parcourir récursivement tous les sous-répertoires et fusionner les fichiers .txt en un seul fichier.

Commande: 
```
python merge_txt.py
```

### 2. Construction du tokenizer

Le tokenizer est basé sur l’algorithme BPE avec des options de prétraitement pour le chinois traditionnel, notamment :
- Conversion via OpenCC
- Normalisation des variantes via Unihan

2.1 Script

Fichier : `tokenizer.py`

Commande: 
```
python3 tokenizer.py \
  --corpus ../dataset/daizhigev20/daizhige_corpus.txt \
  --out_dir ../tokenizer/guwen_tokenizer_bpe_space \
  --vocab_size 80000 \
  --min_freq 2 \
  --use_opencc \
  --use_unihan \
  --unihan_file ../dataset/Unihan/Unihan_Variants.txt
```


### 3. Préparation des données pour l’entraînement

3.1 Découpage du corpus en jeu d’entraînement et de validation

Script : `split_txt.py`

Ce script permet de découper le fichier `merged_daizhige.txt` en deux fichiers :
- train.txt
- valid.txt

3.2 Conversion en format MDS

Modern BERT utilise le format de données MDS (Mosaic Data Streaming). Ce format permet un chargement plus efficace pendant l’entraînement.

Script : `convert_txt_to_mds.py`

Commandes:
```
python convert_txt_to_mds.py \
  --input ../dataset/daizhigev20/train.txt \
  --output ../dataset/daizhigev20/mds/train
```

```
python convert_txt_to_mds.py \
  --input ../dataset/daizhigev20/valid.txt \
  --output ../dataset/daizhigev20/mds/valid
```

### 4. Configuration du modèle

Créer un fichier de configuration YAML pour Composer.

4.1 Chemin du fichier

Placer le fichier `modern_bert.yaml` dans :
ModernBERT/yamls/main/modern_bert.yaml

### 5. Lancement de l’entraînement

Se placer dans le répertoire ModernBERT et exécuter la commande suivante :
```
composer main.py yamls/main/modern_bert.yaml
```