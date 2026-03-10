import os

# Create SRC folder structure
src_structure = {
    'src': [
        'data_preprocessing.py',
        'feature_engineering.py', 
        'model_building.py',
        'model_training.py',
        'model_prediction.py',
        'utils.py'
    ],
    'models': [],
    'config': ['config.py']
}

# Create folders and files
for folder, files in src_structure.items():
    os.makedirs(folder, exist_ok=True)
    print(f"Folder created: {folder}/")
    
    for file in files:
        filepath = os.path.join(folder, file)
        with open(filepath, 'w') as f:
            f.write(f'# {file}\n')
        print(f"File created: {filepath}")

print("\n SRC STRUCTURE READY!")
print("Now we'll implement each module step by step")
