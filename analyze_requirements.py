import re

def analyze():
    with open('notebook_descriptions.txt', 'r') as f:
        content = f.read()
    
    entries = content.split('-' * 40)
    coding_tasks = []
    conceptual_tasks = []
    
    for entry in entries:
        if not entry.strip(): continue
        
        filename_match = re.search(r'FILE: (.+)', entry)
        desc_match = re.search(r'DESC: ([\s\S]+)', entry)
        
        if filename_match:
            filename = filename_match.group(1).strip()
            # Check for coding keywords or frameworks
            is_coding = False
            desc_text = desc_match.group(1) if desc_match else ""
            
            # Heuristics for coding
            keywords = ['Implementação', 'Código', 'Exercício', 'Prática', 'Calculando', 'Gerando', 'Plotando', 'Exemplo Prático']
            frameworks = ['pandas', 'numpy', 'scipy', 'matplotlib', 'seaborn', 'sklearn', 'statsmodels', 'tensorflow', 'keras', 'pyod']
            
            # "Nenhum" explicitly means conceptual usually, but sometimes "Nenhum (foco conceitual)"
            if "Frameworks Sugeridos**: Nenhum" in desc_text or "N/A" in desc_text:
                is_coding = False
            else:
                for kw in keywords:
                    if kw in desc_text:
                        is_coding = True
                        break
                for fw in frameworks:
                    if fw in desc_text.lower():
                        is_coding = True
                        break
            
            if is_coding:
                coding_tasks.append(filename)
            else:
                conceptual_tasks.append(filename)
                
    with open('coding_tasks_list.txt', 'w') as f:
        for t in coding_tasks:
            f.write(f"{t}\n")
            
    print(f"Total entries: {len(coding_tasks) + len(conceptual_tasks)}")
    print(f"Coding tasks: {len(coding_tasks)}")
    print(f"Conceptual tasks: {len(conceptual_tasks)}")
    print("\nSample Coding Tasks:")
    for t in coding_tasks[:10]:
        print(f"- {t}")

if __name__ == "__main__":
    analyze()
