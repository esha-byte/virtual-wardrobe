# Virtual Closet + LLM Personal Shopper

This repository contains a demonstration application for wardrobe organization and event-based outfit recommendations. The application builds a virtual closet from user-uploaded images and uses retrieval and language models to suggest outfits and identify purchase gaps.

## Overview

The system extracts features from clothing images, stores them in a vector database, and provides a conversational interface to generate outfit recommendations. It is intended as a portfolio project to show retrieval augmented generation, embeddings, and basic personalization.

## Features

- Virtual closet with image upload and persistent storage per user
- Image captions and basic color detection for each item
- CLIP embeddings for search and similarity
- Vector backends: FAISS (default), Qdrant, or Milvus
- Event-based outfit recommendations using an LLM
- Optional PIN gate for basic demo access
- Insights tab with clustering of items for organization

## Architecture

- Embeddings: CLIP (openai/clip-vit-base-patch32)
- Captions: BLIP (Salesforce/blip-image-captioning-base)
- LLM orchestration: Hugging Face Inference API if configured; otherwise flan-t5-large as a local fallback
- Retrieval: FAISS, Qdrant, or Milvus
- UI: Gradio

## Setup

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Optional configuration for a stronger LLM via the Hugging Face Inference API

```bash
export HF_TOKEN=hf_your_token
export LLM_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct
```

3) Optional vector backend

```bash
export VECTOR_BACKEND=faiss        # or qdrant or milvus
```

4) Optional PIN gate

```bash
export PIN_CODE=1234
```

5) Seed sample items and start the application

```bash
python demo_seed.py
python app.py
```

## Running with Docker

```bash
docker build -t virtual-closet .
docker run --rm -p 7860:7860 -v $(pwd)/data:/app/data virtual-closet
```

## docker-compose with Qdrant

```bash
cp .env.example .env
docker compose up --build
# App: http://localhost:7860
# Qdrant: http://localhost:6333
```

## Deploying to Hugging Face Spaces

- Create a Gradio Space
- Upload the repository contents
- Optionally add secrets for HF_TOKEN and LLM_MODEL_ID
- Use a GPU hardware preset for improved performance

## Tests

```bash
pytest -q
```

## Repository structure

```
.
├── app.py
├── requirements.txt
├── sample_items/
├── demo_seed.py
├── assets/screenshot.png
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .github/workflows/ci-docker.yml
├── .github/workflows/deploy-to-hf-space.yml
├── scripts/deploy_to_space.py
├── tests/
│   ├── test_colors.py
│   └── test_minimal.py
└── LICENSE
```

## Notes

This repository is a demonstration and is not optimized for production. It does not provide authentication or access controls beyond an optional PIN for gating. On CPU, image captioning and embedding will be slower. For larger closets or multi-user deployments, use a managed vector service and add proper authentication.
