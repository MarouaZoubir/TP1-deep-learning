import os
import numpy as np
import torch
import faiss
from torch.utils.tensorboard import SummaryWriter

print("=== Environment ===")
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("FAISS:", faiss.__version__)
print("TensorBoard: OK")

print("\n=== GPU ===")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n=== MovieLens data ===")
raw = os.environ.get("TP8_RAW", "")
for filename in ["ratings.dat", "movies.dat", "users.dat"]:
    path = os.path.join(raw, filename)
    print(f"{filename}: {'OK' if os.path.isfile(path) else 'MISSING'} ({path})")

print("\n=== FAISS sanity check ===")
rng = np.random.default_rng(42)
xb = rng.normal(size=(100, 16)).astype("float32")
xq = rng.normal(size=(5, 16)).astype("float32")

index = faiss.IndexFlatIP(16)
index.add(xb)
D, I = index.search(xq, 5)

torch_scores = torch.from_numpy(xq) @ torch.from_numpy(xb).T
torch_I = torch.topk(torch_scores, 5, dim=1).indices.numpy()

print("FAISS vs PyTorch top-5:", np.array_equal(I, torch_I))
print("FAISS test: OK" if np.array_equal(I, torch_I) else "WARNING: results differ")
