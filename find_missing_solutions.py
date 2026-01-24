import solutions_db

with open('coding_tasks_list.txt', 'r') as f:
    required_tasks = [line.strip() for line in f if line.strip()]

existing_solutions = solutions_db.solutions.keys()

missing = [task for task in required_tasks if task not in existing_solutions]

print(f"Total Required: {len(required_tasks)}")
print(f"Total Implemented: {len(existing_solutions)}")
print(f"Missing: {len(missing)}")
for m in missing:
    print(m)
