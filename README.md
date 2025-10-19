EMNIST training example using PyTorch

Files:
- `emnist1.py`: training script that downloads EMNIST (letters split), trains a small CNN, prints test accuracy and saves `accuracy.png` and `best_model.pt`.
- `requirements.txt`: Python packages required.

Quick start (PowerShell on Windows):

```powershell
python -m pip install -r requirements.txt
python emnist1.py --data-root ./data --work-dir ./output --epochs 12 --batch-size 256
```

Notes:
- The script stops early if test accuracy >= 85%.
- If you have a GPU, PyTorch will use it automatically.
