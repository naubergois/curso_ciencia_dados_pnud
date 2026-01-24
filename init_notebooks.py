
import os
import json

base_dir = "/Users/naubergois/curso_ciencia_dados_pnud/curso_trf5_data_science/notebooks_pnud/part_11"

minimal_nb = {
 "cells": [],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

if os.path.exists(base_dir):
    for filename in os.listdir(base_dir):
        if filename.endswith(".ipynb"):
            filepath = os.path.join(base_dir, filename)
            # Check if empty or invalid
            try:
                with open(filepath, 'r') as f:
                    content = f.read()
                    if not content.strip():
                        raise ValueError("Empty file")
                    json.loads(content)
            except (ValueError, json.JSONDecodeError):
                print(f"Initializing {filename}...")
                with open(filepath, 'w') as f:
                    json.dump(minimal_nb, f, indent=4)
