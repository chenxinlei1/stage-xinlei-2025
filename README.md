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

### Tokenizer basique

Tokenizer basique

Chemin du tokenizer basique :
```
tokenizer/guwen_tokenizer_basique
```

Procédure en deux étapes :
1. Script `tokenizer_basique.py`

Commande :
```
python tokenizer_basique.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.txt \
  --out_dir ../tokenizer/guwen_tokenizer_basique
```

Ajustement du vocabulaire à un multiple de 64 :

2. Script : `pad_vocab_to_multiple.py`

Commandes : 
```
python pad_vocab_to_multiple.py --tok_dir ../tokenizer/guwen_tokenizer_basique/hf_tokenizer
```



### Tokenizer + variantes

Le tokenizer est construit en deux étapes :

1. Génération de la table des variantes (TSV) à partir de Unihan_Variants.txt

Script : `gen_variants_tsv.py`

Commande :
```
python gen_variants_tsv.py \
  --unihan ../dataset/Unihan/Unihan_Variants.txt \
  --out ../dataset/variants.tsv
```

Sortie :
`variant.tsv`

2. 
Entraînement du tokenizer avec prise en compte des variantes

Script : `tokenizer2.py`

Commande : 
```
python tokenizer2.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.txt \
  --out_dir ../tokenizer/guwen_tokenizer \
  --variants ../dataset/variants.tsv
```

À la fin, deux sorties sont disponibles :

`guwen_char_tokenizer.json` (format brut de HuggingFace tokenizers)

`hf_tokenizer/` (format compatible avec transformers)

3.
Tokenizer par décomposition

Cette variante construit le tokenizer à partir de composants graphiques (https://github.com/cjkvi/cjkvi-ids/blob/master/ids.txt)

Script : `convert_ids_to_tsv.py`

Sorite : `decomposition.tsv`

Pré-traitement + décomposition : `decompose_corpus.py` — normalise (NFKC), supprime les blancs, applique la table des variantes (TSV) et remplace chaque caractère par sa séquence de composants

Command :

```
python -u decompose_corpus.py \
  --input ../dataset/daizhigev20/merged_daizhige.txt \
  --variants ../dataset/variants.tsv \
  --decomp ../dataset/cjkvi-ids/decomposition.tsv \
  --output ../dataset/daizhigev20/merged_daizhige.decomp.txt
```

Entraînement BPE sur le corpus décomposé : `train_decomp_tokenizer.py`

Command :

```
python train_decomp_tokenizer.py \
  --corpus ../dataset/daizhigev20/merged_daizhige.decomp.txt \
  --out_dir ../tokenizer/guwen_decomp_bpe \
  --vocab_size 80000 \
  --min_freq 2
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

Placer les fichiers `modern_bert.yaml`, `modern_bert_small.yaml`, `modern_bert_medium.yaml` dans :
ModernBERT/yamls/main/

5. Lancement de l’entraînement

Placez-vous dans le répertoire ModernBERT et exécutez l’une des commandes suivantes selon la taille du modèle souhaitée :

Petit modèle :
```
composer main.py yamls/main/modern_bert_small.yaml

```

Modèle moyen :
```
composer main.py yamls/main/modern_bert_medium.yaml

```

### 6. Tester le modèle (tokenizer basique)

Script: ModernBert/scripts/test_model.py

Commandes: 
```
PYTHONPATH=$(pwd) python scripts/test_model.py   --ckpt ./modern-bert-base-uncased/ckpt/latest-rank0.pt   --tokenizer ../tokenizer2/guwen_tokenizer_char/hf_tokenizer
```
