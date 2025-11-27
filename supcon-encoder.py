import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import numpy as np
import random
import os

torch.set_num_threads(2)

# =========================================================
# 1. Configuration
# =========================================================
DATA_PATH_1 = "/kaggle/input/vit-augmented/augmented_data/image_embeddings_augmented_2.pt"
DATA_PATH = "/kaggle/input/vit-augmented/augmented_data/image_embeddings_augmented_1.pt"
SAVE_DIR = "/kaggle/working/"
BATCH_SIZE = 16384 #8192
EPOCHS = 5000
LR = 1e-5
TEST_FRACTION = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#DEVICE = "cpu"
print(f"Using device: {DEVICE}")

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# 2. Load Dataset
# =========================================================
data = torch.load(DATA_PATH)
embeddings = data["embeddings"]
labels = data["labels"]

data1 = torch.load(DATA_PATH_1)
embeddings1 = data1["embeddings"]
labels1 = data1["labels"]

embeddings = torch.cat((embeddings, embeddings1), dim=0)
labels = torch.cat((labels, labels1), dim=0)

print(f"Loaded embeddings: {embeddings.shape}, labels: {labels.shape}")

# =========================================================
# 3. Dataset Class
# =========================================================
class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels, alternate_labels=False):
        self.embeddings = embeddings
        self.labels = labels

        if alternate_labels:
            self._reorder_labels()

    def _reorder_labels(self):
        """Reorder samples so labels alternate 0,1,0,1,... if possible."""
        label0_idx = (self.labels == 0).nonzero(as_tuple=True)[0]
        label1_idx = (self.labels == 1).nonzero(as_tuple=True)[0]
        min_len = min(len(label0_idx), len(label1_idx))
        interleaved_idx = torch.stack(
            [label0_idx[:min_len], label1_idx[:min_len]], dim=1
        ).flatten()
        remaining = torch.cat([label0_idx[min_len:], label1_idx[min_len:]])
        new_idx = torch.cat([interleaved_idx, remaining])
        self.embeddings = self.embeddings[new_idx]
        self.labels = self.labels[new_idx]

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


# =========================================================
# 4. Model Definition
# =========================================================
class Encoder(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim//2, hidden_dim//4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim//4, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64)
        )

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim=512, projection_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim)
        )

    def forward(self, x):
        return self.net(x)


class SupConModel(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, projection_dim=64):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim)
        self.projection_head = ProjectionHead(64, projection_dim)

    def forward(self, x):
        features = self.encoder(x)
        z = self.projection_head(features)
        z = nn.functional.normalize(z, dim=1)
        return z


# =========================================================
# 5. Supervised Contrastive Loss
# =========================================================
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        contrast_feature = features
        anchor_feature = contrast_feature
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature
        )

        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask-out self contrast cases
        logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0]).to(device)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -mean_log_prob_pos
        loss = loss.mean()
        return loss


# =========================================================
# 6. Dataset Split
# =========================================================
dataset = EmbeddingDataset(embeddings, labels, alternate_labels=True)
n_test = int(len(dataset) * TEST_FRACTION)
n_train = len(dataset) - n_test
train_dataset, test_dataset = random_split(dataset, [n_train, n_test])
print(f"Train samples: {n_train}, Test samples: {n_test}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================================================
# 7. Initialize Model, Loss, Optimizer
# =========================================================
model = SupConModel(input_dim=768, hidden_dim=512, projection_dim=32).to(DEVICE)
# wrap in DataParallel for 2 GPUs on Kaggle
model = torch.nn.DataParallel(model)
criterion = SupConLoss(temperature=0.006)
optimizer = optim.Adam(model.parameters(), lr=LR)

best_loss = float("inf")
best_model_path = os.path.join(SAVE_DIR, "best_model.pt")

# =========================================================
# 8. Training Loop with Checkpointing
# =========================================================
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        z = model(x)
        loss = criterion(z, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # Evaluate
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            z = model(x)
            loss = criterion(z, y)
            total_val_loss += loss.item()

    avg_val_loss = total_val_loss / len(test_loader)
    print(f"Epoch [{epoch}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Save checkpoints
    ckpt_path = os.path.join(SAVE_DIR, f"epoch_{epoch}.pt")
    #torch.save({
        #"epoch": epoch,
        #"model_state": model.state_dict(),
        #"optimizer_state": optimizer.state_dict(),
        #"train_loss": avg_train_loss,
        #"val_loss": avg_val_loss
    #}, ckpt_path)

    # Save best model
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"✅ Saved new best model at epoch {epoch} (val loss={best_loss:.4f})")

print("Training completed.")
print(f"Best model saved to {best_model_path}")
