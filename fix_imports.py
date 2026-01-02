import os

# Create __init__.py files
init_files = ["app/__init__.py", "tests/__init__.py"]
for file in init_files:
    if not os.path.exists(file):
        with open(file, 'w') as f:
            f.write("# Package marker\n")
        print(f"Created: {file}")

# Update test_api.py
test_file = "tests/test_api.py"
if os.path.exists(test_file):
    with open(test_file, 'r') as f:
        content = f.read()
    
    # Check if import fix is already there
    if "sys.path.insert" not in content:
        new_content = '''import sys
import os
from pathlib import Path

# Add the parent directory to the Python path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

# Rest of your test code...
'''
        # Try to preserve existing tests
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if 'from app.main import app' in line or 'import app' in line:
                lines[i] = ''
        
        with open(test_file, 'w') as f:
            f.write(new_content + '\n'.join(lines))
        
        print(f"Updated: {test_file}")

print("✅ Fixed import issues!")