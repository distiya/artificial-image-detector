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
CSV_PATH = "./train.csv"
OUTPUT_PATH = "./image_embeddings_augmented.pt"
MODEL_NAME = "vit_base_patch16_224"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Number of augmented versions per original image
NUM_AUGS_PER_IMAGE = 20  # e.g. 2 augmented + 1 original → 3× dataset

print(f"Using device: {DEVICE}")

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
            features = self.model.forward_features(x)
            cls_token = features[:, 0]
            cls_token = torch.nn.functional.normalize(cls_token, dim=-1)
        return cls_token

# Initialize model
model = ViT_Embedder().to(DEVICE)

# ======================================================
# 3. Image Preprocessing and Augmentation
# ======================================================
# Base transform (resize + normalize)
base_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# Augmentation transform (random variations)
aug_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
    transforms.RandomApply([
        transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0))
    ], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# ======================================================
# 4. Load Labels
# ======================================================
df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} samples from {CSV_PATH}")

# ======================================================
# 5. Generate Embeddings (with Augmentation)
# ======================================================
all_embeddings = []
all_labels = []

batch_imgs, batch_labels = [], []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating embeddings with augmentation"):
    img_path = os.path.join(IMAGE_DIR, row["file_name"])
    if not os.path.exists(img_path):
        continue

    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"Skipping {img_path}: {e}")
        continue

    # --- Original image ---
    try:
        x_orig = base_transform(img)
        batch_imgs.append(x_orig)
        batch_labels.append(row["label"])
    except Exception as e:
        print(f"Error on original transform for {img_path}: {e}")
        continue

    # --- Augmented versions ---
    for _ in range(NUM_AUGS_PER_IMAGE):
        try:
            x_aug = aug_transform(img)
            batch_imgs.append(x_aug)
            batch_labels.append(row["label"])  # same label as original
        except Exception as e:
            print(f"Error on augmentation for {img_path}: {e}")
            continue

    # --- Process batch ---
    if len(batch_imgs) >= BATCH_SIZE:
        batch = torch.stack(batch_imgs[:BATCH_SIZE]).to(DEVICE)
        cls_tokens = model(batch).cpu()
        all_embeddings.append(cls_tokens)
        all_labels.extend(batch_labels[:BATCH_SIZE])

        batch_imgs = batch_imgs[BATCH_SIZE:]
        batch_labels = batch_labels[BATCH_SIZE:]

# Handle remaining images
if batch_imgs:
    batch = torch.stack(batch_imgs).to(DEVICE)
    cls_tokens = model(batch).cpu()
    all_embeddings.append(cls_tokens)
    all_labels.extend(batch_labels)

# ======================================================
# 6. Save Embeddings
# ======================================================
all_embeddings = torch.cat(all_embeddings, dim=0)
all_labels = torch.tensor(all_labels, dtype=torch.long)

print(f"\nFinal Embeddings shape: {all_embeddings.shape}")
print(f"Final Labels shape: {all_labels.shape}")

torch.save({
    "embeddings": all_embeddings,
    "labels": all_labels,
}, OUTPUT_PATH)

print(f"✅ Saved augmented embeddings to {OUTPUT_PATH}")
print(f"Total samples (original + augmented): {len(all_labels)}")

