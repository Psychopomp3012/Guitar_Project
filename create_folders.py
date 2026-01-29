import os

strings = ["lowE", "A", "D", "G", "B", "highE"]

for s in strings:
    for f in range(19):
        path = f"dataset/{s}_{f}"
        os.makedirs(path, exist_ok=True)

print("Folders created")
