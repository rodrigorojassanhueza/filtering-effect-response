import os
import re

directories_to_scan = ['src', 'tests']
replacements = {
    r'efecto_filtrado\.metadata': 'efecto_filtrado.core.database',
    r'efecto_filtrado\.validation': 'efecto_filtrado.replication',
    r'efecto_filtrado\.plotting': 'efecto_filtrado.io',
    r'efecto_filtrado\.intensity_measures': 'efecto_filtrado.processing',
    r'efecto_filtrado\.damiani': 'efecto_filtrado.damiani_sensitivity'
}

for d in directories_to_scan:
    for root, dirs, files in os.walk(d):
        for f in files:
            if f.endswith('.py'):
                path = os.path.join(root, f)
                with open(path, 'r', encoding='utf-8') as file:
                    content = file.read()
                
                new_content = content
                for old, new in replacements.items():
                    new_content = re.sub(old + r'\b', new, new_content)
                
                if new_content != content:
                    with open(path, 'w', encoding='utf-8') as file:
                        file.write(new_content)
                    print(f"Updated imports in {path}")
