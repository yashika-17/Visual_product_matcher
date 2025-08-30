"""
Visual Product Matcher - Gradio app

Features:
- Upload image OR paste image URL (both supported)
- Shows uploaded preview
- Precomputes product embeddings from products.csv (image URLs)
- Finds visually similar products (cosine similarity on CLIP image embeddings)
- Filter results by category and minimum similarity score
- Shows gallery + details table
- Caches embeddings in data/ for faster rebuilds in Spaces
"""

import os
import io
import json
import time
import traceback
from pathlib import Path
from typing import Optional, List, Tuple

import requests
import numpy as np
import pandas as pd
from PIL import Image
import gradio as gr
from sentence_transformers import SentenceTransformer

# Config
MODEL_NAME = "clip-ViT-B-32"       # sentence-transformers wrapper for CLIP
CSV_FILE = "products.csv"
DATA_DIR = Path("data")
EMBED_FILE = DATA_DIR / "embeddings.npy"
META_FILE = DATA_DIR / "meta.json"

os.makedirs(DATA_DIR, exist_ok=True)

# Load model once
print("Loading model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)

# Utilities
def find_similar_text(query: str, top_k: int = 12, min_score: float = 0.25, category: str = "All"):
    # Encode text query into embedding
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")[0]
    sims = cosine_scores(q_emb, EMBEDDINGS)
    idxs = np.argsort(-sims)
    results = []
    for i in idxs:
        if sims[i] < min_score:
            continue
        m = META[int(i)]
        if category != "All" and m.get("category","") != category:
            continue
        results.append({"id": m.get("id"), "name": m.get("name"), "category": m.get("category"),
                        "description": m.get("description"), "image_url": m.get("image_url"),
                        "score": float(sims[i])})
        if len(results) >= top_k:
            break
    return results

def fetch_image(url: str, timeout: int = 10) -> Optional[Image.Image]:
    """Fetch image from URL and return PIL.Image or None."""
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception as e:
        print("Fetch fail:", url, "|", e)
        return None

def encode_images(images: List[Image.Image], batch_size: int = 8) -> np.ndarray:
    """Encode list of PIL images with the model. Returns normalized embeddings (n, d)."""
    embs = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        arr = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        embs.append(arr)
    return np.vstack(embs).astype("float32")

def build_index_from_csv(csv_path: str) -> Tuple[np.ndarray, List[dict]]:
    """Build embeddings and metadata from CSV. Returns (embeddings, meta_list)."""
    print("Reading CSV:", csv_path)
    df = pd.read_csv(csv_path)
    # Expected columns: id,name,category,description,image_url OR similar
    # Normalize column names if different
    expected_cols = ["id", "name", "category", "description", "image_url"]
    # Attempt to map common variations
    col_map = {}
    for c in df.columns:
        lower = c.strip().lower()
        if lower in ("id", "product_id"):
            col_map["id"] = c
        elif lower in ("name", "product_name"):
            col_map["name"] = c
        elif lower in ("category",):
            col_map["category"] = c
        elif lower in ("description", "desc"):
            col_map["description"] = c
        elif lower in ("image", "image_url", "img_url", "imageurl"):
            col_map["image_url"] = c
    # Ensure at least name and image_url exist
    if "name" not in col_map or "image_url" not in col_map:
        raise RuntimeError("products.csv must include columns for name (product name) and image_url (image links). Columns found: " + ", ".join(df.columns))

    images = []
    meta = []
    for idx, row in df.iterrows():
        url = str(row[col_map["image_url"]]).strip()
        name = str(row[col_map["name"]])
        cat = str(row[col_map["category"]]) if "category" in col_map else ""
        desc = str(row[col_map["description"]]) if "description" in col_map else name
        # fetch image (best-effort). If fetch fails, we will still create a text-only embedding later.
        img = fetch_image(url)
        if img is not None:
            images.append(img)
            meta.append({"id": str(row[col_map.get("id", idx)]), "name": name, "category": cat, "description": desc, "image_url": url})
        else:
            # We'll include a meta entry and create a text-only embedding placeholder later
            print(f"Warning: failed to fetch image for product '{name}', url: {url}")
            # Use a placeholder white image for embedding from text fallback
            images.append(Image.new("RGB", (224, 224), color=(255,255,255)))
            meta.append({"id": str(row[col_map.get("id", idx)]), "name": name, "category": cat, "description": desc, "image_url": url, "note": "image_fetch_failed"})

    # Encode images -> image embeddings
    embeddings = encode_images(images, batch_size=8)  # normalized
    # For items where we used placeholder due to fetch failure, we combine image embedding with text embedding below
    # Also create text embeddings for fallback and optional combination
    texts = [m["name"] + " " + m.get("description","") for m in meta]
    text_embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    # Combine image + text embeddings: average (gives robustness when image fetch failed)
    combined = (embeddings + text_embeddings) / 2.0
    # Normalize combined
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    combined = combined / (norms + 1e-10)

    # Save artifacts
    np.save(EMBED_FILE, combined)
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("Saved embeddings and meta to data/")
    return combined, meta

def ensure_index():
    """Load or build embeddings + meta. Returns embeddings (n,d) and meta list."""
    if EMBED_FILE.exists() and META_FILE.exists():
        try:
            emb = np.load(EMBED_FILE)
            with open(META_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
            # sanity
            if len(emb) != len(meta):
                print("Embedding/meta length mismatch, rebuilding index.")
                raise Exception("rebuild")
            return emb, meta
        except Exception:
            print("Failed to load cached artifacts - rebuilding.")
    # Build from CSV
    embeddings, meta = build_index_from_csv(CSV_FILE)
    return embeddings, meta

# Build or load index at startup
try:
    EMBEDDINGS, META = ensure_index()
    DIM = EMBEDDINGS.shape[1]
    print(f"Loaded index: {len(META)} products, dim={DIM}")
except Exception as e:
    print("Fatal: could not build index:", e)
    traceback.print_exc()
    raise

# Precompute category list for UI
CATEGORIES = sorted({m.get("category","").strip() for m in META if m.get("category","").strip()})
CATEGORIES = ["All"] + [c for c in CATEGORIES if c]

# Search logic
def cosine_scores(query_emb: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Assumes normalized embeddings; returns cosine similarity scores."""
    query_emb = query_emb.reshape(1, -1)
    return (embeddings @ query_emb.T).squeeze()

def find_similar(query_image: Image.Image, top_k: int = 12, min_score: float = 0.25, category: str = "All"):
    # encode query image
    q_emb = model.encode(query_image, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    sims = cosine_scores(q_emb, EMBEDDINGS)
    # sort descending
    idxs = np.argsort(-sims)
    results = []
    for i in idxs:
        if sims[i] < min_score:
            continue
        m = META[int(i)]
        if category != "All" and m.get("category","") != category:
            continue
        results.append({"id": m.get("id"), "name": m.get("name"), "category": m.get("category"), "description": m.get("description"), "image_url": m.get("image_url"), "score": float(sims[i])})
        if len(results) >= top_k:
            break
    return results

# Gradio UI
def handle_search(uploaded_image, image_url, text_query, min_score, top_k, category):
    try:
        # Case 1: Text query
        if text_query and text_query.strip() != "":
            results = find_similar_text(
                text_query.strip(),
                top_k=top_k,
                min_score=min_score,
                category=category,
            )
            preview_img = None  # no preview for text search

        # Case 2: Image input (upload or URL)
        else:
            if uploaded_image is None and (not image_url or str(image_url).strip() == ""):
                raise gr.Error("Please upload an image, paste an image URL, or enter a text query.")

            query_img = uploaded_image
            if query_img is None:
                query_img = fetch_image(image_url)
                if query_img is None:
                    raise gr.Error("Could not fetch the image from the provided URL.")

            results = find_similar(
                query_img,
                top_k=top_k,
                min_score=min_score,
                category=category,
            )
            preview_img = query_img

        # Build outputs
        gallery, table = [], []
        for r in results:
            caption = f"{r['name']} — {r['category']} — Score: {r['score']:.3f}"
            gallery.append([r["image_url"], caption])
            table.append([
                r["id"],
                r["name"],
                r["category"],
                f"{r['score']:.3f}",
                r["description"],
                r["image_url"],
            ])

        return preview_img, gallery, table

    except Exception as e:
        print("Search failed:", e)
        traceback.print_exc()
        raise gr.Error("Search failed. See logs.")

with gr.Blocks(css="""
#container {max-width:1100px; margin: 0 auto;}
""") as demo:
    gr.Markdown("# 🔎 Visual Product Matcher")
    gr.Markdown("Upload an image **or** paste an image URL. Results are found by CLIP image embeddings and displayed with similarity scores. Use filters to restrict by category or minimum similarity.")
    with gr.Row():
        with gr.Column(scale=6):
            text_query = gr.Textbox(label="Search by Text", placeholder="e.g. running shoes, black sneakers")
            uploaded = gr.Image(type="pil", label="Upload Image")
            url_input = gr.Textbox(label="…or Image URL", placeholder="https://example.com/image.jpg")
            with gr.Row():
                min_score = gr.Slider(0.0, 1.0, value=0.25, step=0.01, label="Minimum similarity score")
                top_k = gr.Slider(1, 24, value=12, step=1, label="Max results")
            category = gr.Dropdown(choices=CATEGORIES, value="All", label="Category filter")
            search_btn = gr.Button("🔍 Search")
        with gr.Column(scale=4):
            preview = gr.Image(label="Query preview", height=320)
    results_gallery = gr.Gallery(label="Similar products (click to expand)", columns=3, height="auto")
    results_table = gr.Dataframe(headers=["ID", "Name", "Category", "Score", "Description", "Image URL"], interactive=False)

    search_btn.click(fn=handle_search, inputs=[uploaded, url_input,text_query, min_score, top_k, category], outputs=[preview, results_gallery, results_table])

    gr.Markdown("**Notes:** This app precomputes embeddings at startup and caches them in `data/`. If you update `products.csv`, delete `data/embeddings.npy` and `data/meta.json` to force rebuild.")

if __name__ == "__main__":
    demo.launch(share=True)
