import os
import json

def extract_descriptions(root_dir):
    manifest = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".ipynb"):
                filepath = os.path.join(dirpath, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        nb = json.load(f)
                        # Assuming the first cell is the description
                        if nb['cells'] and nb['cells'][0]['cell_type'] == 'markdown':
                            description = "".join(nb['cells'][0]['source'])
                            manifest.append(f"FILE: {filename}\nPATH: {filepath}\nDESC: {description}\n" + "-"*40)
                except Exception as e:
                    print(f"Error reading {filename}: {e}")
    
    with open('notebook_descriptions.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(manifest))

if __name__ == "__main__":
    extract_descriptions("/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud")
