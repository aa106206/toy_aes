"""Run the unchanged official baseline with only train/val visible."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='4'
from pathlib import Path
import subprocess
import sys
import tempfile
root=Path(__file__).resolve().parents[1]
os.chdir(root)
with tempfile.TemporaryDirectory(prefix='toy_aes_val_') as tmp:
    for name in ('train.jsonl','val.jsonl'):
        (Path(tmp)/name).symlink_to(root/'data'/name)
    subprocess.run([sys.executable,'baseline.py','--data',tmp,'--out','runs/baseline_val'],check=True)
