
import os
import solutions_db

# Get all notebook files
notebook_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud"
all_notebooks = []
for root, dirs, files in os.walk(notebook_dir):
    for file in files:
        if file.endswith(".ipynb"):
            all_notebooks.append(file)

# Get implemented solutions
implemented = solutions_db.solutions.keys()

# Find differences
missing_specific_implementation = [nb for nb in all_notebooks if nb not in implemented]

print(f"Total Notebooks: {len(all_notebooks)}")
print(f"Implemented Specifics: {len(implemented)}")
print(f"Falling back to Generic: {len(missing_specific_implementation)}")

print("\n--- Notebooks needing specific implementation ---")
for nb in sorted(missing_specific_implementation):
    print(nb)
