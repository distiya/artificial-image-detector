# Detecting AI Vs Human-Generated Images - Attention Seekers

## Proposed Architecture

![architecture](resource/adl-project-final-architecture.png "")

## Run Book

1. Run [aug-embedding-prepare](aug-embedding-prepare.py) to generate 768 dimension train embeddings with image augmentation.
2. Run [test-embedding-prepare](test-embedding-prepare.py) to generate 768 dimension test embeddings.
3. Run [supcon-encoder](supcon-encoder.py) to train the encoder which is designed to generate 512 dimension embedding using supervised contrastive loss function.
4. Run [milvius-store](milvius-store.py) to store 512 dimension embedding in MilviusLite vector database and perform KNN search.