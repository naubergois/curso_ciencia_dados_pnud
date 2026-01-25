
import os
import json

root_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"

default_code = """# --- EXERCÍCIO / MÃO NA MASSA ---
# Este notebook foi gerado automaticamente para garantir que você tenha um espaço para praticar.
# O conceito deste slide pode ser teórico, mas tente implementar algo relacionado abaixo.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Ambiente configurado com sucesso!")
print("Tente carregar um dataset ou criar um DataFrame de exemplo.")

# Exemplo sugerido:
# df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
# print(df)
"""

count_filled = 0

for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        if filename.endswith(".ipynb"):
            filepath = os.path.join(dirpath, filename)
            try:
                # Read
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if not content.strip():
                        nb = {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
                    else:
                        nb = json.loads(content)
                
                # Check for code cells
                has_code = False
                if 'cells' in nb:
                    for cell in nb['cells']:
                        if cell['cell_type'] == 'code' and ''.join(cell.get('source', [])).strip():
                            has_code = True
                            break
                
                # Fill if empty
                if not has_code:
                    print(f"Filling empty notebook: {filename}")
                    
                    new_cell = {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": default_code.splitlines(keepends=True)
                    }
                    
                    # Ensure basic metadata exists
                    if "metadata" not in nb:
                        nb["metadata"] = {
                            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                            "language_info": {"name": "python", "version": "3.8"}
                        }
                    if "cells" not in nb:
                        nb["cells"] = []
                        
                    nb["cells"].append(new_cell)
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(nb, f, indent=4)
                    count_filled += 1
                    
            except Exception as e:
                print(f"Error processing {filename}: {e}")

print(f"Total notebooks filled: {count_filled}")
