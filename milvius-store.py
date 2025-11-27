import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import numpy as np
import pandas as pd
import random
import os
from collections import defaultdict

from pymilvus import (
    MilvusClient,
    FieldSchema,
    CollectionSchema,
    DataType
)

from pymilvus.milvus_client import IndexParams

# =========================================================
# 1. Dataset Definition
# =========================================================
class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


# =========================================================
# 2. Encoder Definition (same as before)
# =========================================================
class Encoder(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim)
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
        self.projection_head = ProjectionHead(hidden_dim, projection_dim)

    def forward(self, x):
        features = self.encoder(x)
        z = self.projection_head(features)
        z = nn.functional.normalize(z, dim=1)
        return features,z

# =========================================================
# 3. Helper functions
# =========================================================

def initialize_db(client, collection_name = "embedding_collection", embedding_dim=512):
    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.INT64,
            is_primary=True,
            auto_id=True
        ),
        FieldSchema(
            name="embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=embedding_dim
        ),
        FieldSchema(
            name="label",
            dtype=DataType.INT64
        ),
    ]
    schema = CollectionSchema(fields, description="Embedding store")
    client.create_collection(
        collection_name,
        schema=schema
    )
    print("Collection created successfully!")

def load_and_merge_embedding_files(paths):
    all_embeddings = []
    all_labels = []
    for path in paths:
        data = torch.load(path)
        all_embeddings.append(data["embeddings"])
        all_labels.append(data["labels"])
    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)
    print(f"Loaded total embeddings: {embeddings.shape}, labels: {labels.shape}")
    return embeddings, labels

def save_train_embeddings(client, data_paths, encoder, batch_size=2048, collection_name="embedding_collection"):
    embeddings, labels = load_and_merge_embedding_files(data_paths)
    dataset = EmbeddingDataset(embeddings, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    print("Inserting data...")

    for batch_emb, batch_lbl in tqdm(loader): # Added tqdm for progress
        batch_emb = batch_emb.to(DEVICE)
        with torch.no_grad():
            encoded,_ = encoder(batch_emb)

        # Convert to list of lists
        encoded = encoded.cpu().numpy().tolist()

        data = [
            {"embedding": emb, "label": int(lbl)}
            for emb, lbl in zip(encoded, batch_lbl)
        ]

        client.insert(collection_name=collection_name, data=data)
    
    print("Data inserted. Creating index...")

    # --- CORRECTED SECTION ---
    # 1. Use the client to prepare the params container
    index_params = client.prepare_index_params()

    # 2. Add the index configuration to that container
    index_params.add_index(
        field_name="embedding", 
        index_type="IVF_FLAT",  
        metric_type="COSINE",
        params={"nlist": 128}  # nlist is required for IVF_FLAT
    )

    # 3. Create the index
    client.create_index(
        collection_name=collection_name,
        index_params=index_params
    )
    # -------------------------

    print("Train embeddings got saved and indexed!!")

def get_weighted_labels(results):
    predictions = []

    for hits in results:
        label_scores = defaultdict(float)
        
        for hit in hits:
            label = hit['entity']['label']
            score = hit['distance'] # In Cosine, higher distance = higher similarity
            
            # Add the similarity score to the label's total
            label_scores[label] += score
            
        # Find the label with the highest accumulated score
        winner = max(label_scores, key=label_scores.get)
        predictions.append(winner)
        
    return predictions

def make_inference(client, test_path, test_csv, encoder, collection_name = "embedding_collection", batch_size=2048, save_path = "./submission.csv"):
    test_df = pd.read_csv(test_csv)
    test_data = torch.load(test_path)
    test_embeddings = test_data["embeddings"]
    test_labels = test_data["labels"]
    test_dataset = EmbeddingDataset(test_embeddings, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    all_preds = []

    for batch_emb, batch_lbl in tqdm(test_loader):
        batch_emb = batch_emb.to(DEVICE)
        with torch.no_grad():
            encoded,_ = encoder(batch_emb)
        # Convert to list of lists
        encoded = encoded.cpu().numpy().tolist()
        results = client.search(
            collection_name=collection_name,
            data=encoded,
            limit=6000,
            search_params={"metric_type": "COSINE"},
            output_fields=["label"]
        )
        labels = get_weighted_labels(results)
        all_preds.extend(labels)

    df = pd.DataFrame({
        "pred_label": all_preds
    })
    test_df["label"] = df["pred_label"]
    test_df.to_csv(save_path, index=False)
    print(f"\n📄 Predictions saved to {save_path}")

# =========================================================
# 4. Configuration
# =========================================================
DATA_PATH_1 = "../augmented_data/image_embeddings_augmented_2.pt"
DATA_PATH = "../augmented_data/image_embeddings_augmented_1.pt"

DATA_PATHS = ["../augmented_data/image_embeddings_augmented_1.pt","../augmented_data/image_embeddings_augmented_2.pt"]

TEST_PATH = "./test_image_embeddings.pt"
TEST_CSV = "./test.csv"

COLLECTION_NAME = "embedding_collection"
DB_URI = "./milvus-lite.db"
EMBEDDING_DIM = 512

ENCODER_PATH = "./best_model.pt"

SAVE_DIR = "."

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Using device: {DEVICE}")

# =========================================================
# 5. Execution
# =========================================================
encoder = SupConModel(input_dim=768, hidden_dim=512, projection_dim=64).to(DEVICE)
state_dict = torch.load(ENCODER_PATH, map_location=DEVICE)
encoder.load_state_dict(state_dict, strict=False)
encoder.eval()
print("✅ Loaded pretrained encoder weights (projection head ignored)")

client = MilvusClient(uri=DB_URI)

initialize_db(client=client, collection_name=COLLECTION_NAME, embedding_dim=EMBEDDING_DIM)
save_train_embeddings(client=client, collection_name=COLLECTION_NAME, data_paths=DATA_PATHS, encoder=encoder, batch_size=2048)
make_inference(client=client, collection_name=COLLECTION_NAME, test_path=TEST_PATH, test_csv=TEST_CSV, encoder=encoder)
