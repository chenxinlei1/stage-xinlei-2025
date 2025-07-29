import os

# Dossier racine contenant les fichiers .txt à fusionner
input_root = '../dataset/daizhigev20'

# Nom du fichier de sortie final
output_file = '../dataset/daizhigev20/merged_daizhige.txt'

# Ouvre le fichier de sortie en mode écriture
with open(output_file, 'w', encoding='utf-8') as outfile:
    # Parcours récursif de tous les sous-dossiers et fichiers
    for root, dirs, files in os.walk(input_root):
        for file in files:
            if file.endswith('.txt'):  # Ne traite que les fichiers .txt
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as infile:
                        # Ajoute une ligne de séparation avec le chemin du fichier source
                        outfile.write(infile.read())
                except Exception as e:
                    # Affiche un avertissement si un fichier ne peut pas être lu
                    print(f"Impossible de lire {file_path} : {e}")

print(f"Fusion terminée. Fichier généré : {output_file}")