"""
Path setup helper for notebooks.

Import this at the start of notebooks to:
1. Add project root to sys.path
2. Set up correct paths for checkpoints and results
"""

import sys
from pathlib import Path

# Get project root (parent of notebooks directory)
if Path.cwd().name == "notebooks":
    PROJECT_ROOT = Path.cwd().parent
else:
    PROJECT_ROOT = Path.cwd()

# Add to sys.path if not already there
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Create directories in project root
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Print confirmation
print(f"✓ Project root: {PROJECT_ROOT}")
print(f"✓ Checkpoints: {CHECKPOINT_DIR}")
print(f"✓ Results: {RESULTS_DIR}")
print(f"✓ Logs: {LOGS_DIR}")
