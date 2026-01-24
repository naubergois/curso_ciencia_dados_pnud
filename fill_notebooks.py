import os
import json
import solutions_db

def fill_notebooks(root_dir):
    count = 0
    filled = 0
    
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".ipynb"):
                filepath = os.path.join(dirpath, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        nb = json.load(f)
                    
                    # Find solution in DB (exact match)
                    solution_code = solutions_db.get_solution(filename)
                    
                    # Force update the LAST code cell
                    last_code_cell = None
                    for cell in nb['cells']:
                        if cell['cell_type'] == 'code':
                            last_code_cell = cell
                    
                    if last_code_cell:
                        # Overwrite the source with the new improved solution
                        last_code_cell['source'] = solution_code.splitlines(keepends=True)
                        updated = True
                    else:
                        # Create a new cell if none exists
                        new_cell = {
                            "cell_type": "code",
                            "execution_count": None,
                            "metadata": {},
                            "outputs": [],
                            "source": solution_code.splitlines(keepends=True)
                        }
                        nb['cells'].append(new_cell)
                        updated = True
                    
                    # If no placeholder found, maybe append a cell? Or assume it's already structured.
                    # The generator put "# Escreva sua solução aqui" in the cell.
                    
                    if updated:
                        with open(filepath, 'w', encoding='utf-8') as f:
                            json.dump(nb, f, indent=4)
                        filled += 1
                    
                    count += 1
                except Exception as e:
                    print(f"Error processing {filename}: {e}")

    print(f"Processed {count} notebooks.")
    print(f"Filled solutions in {filled} notebooks.")

if __name__ == "__main__":
    fill_notebooks("/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud")
