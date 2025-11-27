import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
from torchvision import transforms
import timm
import numpy as np

# ======================================================
# 1. Configuration
# ======================================================
IMAGE_DIR = "./"
CSV_PATH = "./test.csv"
OUTPUT_PATH = "./test_image_embeddings.pt"
MODEL_NAME = "vit_base_patch16_224"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================================================
# 2. Model Definition
# ======================================================
class ViT_Embedder(torch.nn.Module):
    def __init__(self, model_name=MODEL_NAME, pretrained=True):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained)
        self.model.eval()

    def forward(self, x):
        with torch.no_grad():
            features = self.model.forward_features(x)  # (B, seq_len, hidden_dim)
            cls_token = features[:, 0]  # CLS token
            cls_token = torch.nn.functional.normalize(cls_token, dim=-1)
        return cls_token

# Initialize model
model = ViT_Embedder().to(DEVICE)

# ======================================================
# 3. Image Preprocessing
# ======================================================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# ======================================================
# 4. Load Labels
# ======================================================
df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} samples from {CSV_PATH}")

# ======================================================
# 5. Generate Embeddings
# ======================================================
all_embeddings = []
all_labels = []

batch_imgs, batch_labels = [], []

for index, row in tqdm(df.iterrows(), total=len(df), desc="Generating embeddings"):
    img_path = os.path.join(IMAGE_DIR, row["id"])
    if not os.path.exists(img_path):
        continue

    try:
        img = Image.open(img_path).convert("RGB")
        x = transform(img)
    except Exception as e:
        print(f"Skipping {img_path}: {e}")
        continue

    batch_imgs.append(x)
    batch_labels.append(index)

    if len(batch_imgs) == BATCH_SIZE:
        batch = torch.stack(batch_imgs).to(DEVICE)
        cls_tokens = model(batch).cpu()
        all_embeddings.append(cls_tokens)
        all_labels.extend(batch_labels)
        batch_imgs, batch_labels = [], []

# Handle remaining images
if batch_imgs:
    batch = torch.stack(batch_imgs).to(DEVICE)
    cls_tokens = model(batch).cpu()
    all_embeddings.append(cls_tokens)
    all_labels.extend(batch_labels)

# Concatenate all embeddings
all_embeddings = torch.cat(all_embeddings, dim=0)
all_labels = torch.tensor(all_labels, dtype=torch.long)

print(f"Embeddings shape: {all_embeddings.shape}")
print(f"Labels shape: {all_labels.shape}")

# ======================================================
# 6. Save to .pt file
# ======================================================
torch.save({
    "embeddings": all_embeddings,      # Tensor of shape (N, hidden_dim)
    "labels": all_labels,              # Tensor of shape (N,)
}, OUTPUT_PATH)

print(f"✅ Saved embeddings and labels to {OUTPUT_PATH}")

