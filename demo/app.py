# Gradio demo for CLIP: classify an image and search the 60 images by text
import os
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Move to the repo root so paths like results/ and data/ always work
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

# Use the GPU if available, otherwise the CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "openai/clip-vit-base-patch32"

# Load the model and processor once, when the app starts
model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
LOGIT_SCALE = model.logit_scale.exp().item()

# The three classes used in the project
CLASSES = ["dog", "cat", "car"]


# Some transformers versions return a tensor, others an object; this handles both
def to_tensor(out):
    return out if torch.is_tensor(out) else out.pooler_output


# Turn a list of PIL images into normalised vectors
def encode_images(images):
    inputs = processor(images=images, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        feats = to_tensor(model.get_image_features(**inputs))
    return feats / feats.norm(dim=-1, keepdim=True)


# Turn a list of texts into normalised vectors
def encode_texts(texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        feats = to_tensor(model.get_text_features(**inputs))
    return feats / feats.norm(dim=-1, keepdim=True)


# The two prompt styles we compare, encoded once
PROMPTS = {
    "Bare label": CLASSES,
    "a photo of a [class]": [f"a photo of a {c}" for c in CLASSES],
}
TEXT_FEATS = {name: encode_texts(p) for name, p in PROMPTS.items()}

# Load the saved image embeddings (created in Step 4 of the notebook)
EMB_FILE = Path("results/image_embeddings.pt")
if not EMB_FILE.exists():
    raise FileNotFoundError("results/image_embeddings.pt not found. Run Step 4 of 02_retrieval_and_demo.ipynb first.")
saved = torch.load(EMB_FILE)
IMG_FEATS = saved["feats"].to(DEVICE)
IMG_PATHS = saved["paths"]
IMG_LABELS = saved["labels"]


# Tab 1: predict the class of an uploaded image with both prompt styles
def classify(image):
    if image is None:
        return pd.DataFrame(), None
    feats = encode_images([image.convert("RGB")])

    table_rows = []
    sims_by_template = {}
    for name, tfeats in TEXT_FEATS.items():
        # Cosine similarity between the image and each class prompt
        sims = (feats @ tfeats.T)[0]
        # Scale and softmax to get confidences that add up to 100%
        probs = (LOGIT_SCALE * sims).softmax(dim=-1)
        sims_by_template[name] = sims.cpu().numpy()
        row = {"Template": name, "Prediction": CLASSES[int(probs.argmax())]}
        for c, p in zip(CLASSES, probs.tolist()):
            row[f"{c} (%)"] = round(p * 100, 1)
        table_rows.append(row)
    table = pd.DataFrame(table_rows)

    # Bar chart of the raw similarity scores per class (the "model internals" view)
    x = np.arange(len(CLASSES))
    width = 0.38
    colors = ["#9ca3af", "#2563eb"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (name, sims) in enumerate(sims_by_template.items()):
        bars = ax.bar(x + (k - 0.5) * width, sims, width, label=name, color=colors[k])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Cosine similarity")
    ax.set_ylim(0, max(float(s.max()) for s in sims_by_template.values()) * 1.25)
    ax.set_title("Image-text similarity per class")
    ax.legend()
    plt.tight_layout()
    plt.close(fig)
    return table, fig


# Tab 2: find the top-3 images that match a typed description
def search_images(description):
    if not description or not description.strip():
        return []
    text_feat = encode_texts([description.strip()])
    scores = (IMG_FEATS @ text_feat.T).squeeze(1)
    top = scores.topk(3)
    gallery = []
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        img = Image.open(IMG_PATHS[idx]).convert("RGB")
        gallery.append((img, f"{IMG_LABELS[idx]} | score {score:.3f}"))
    return gallery


# Build the Gradio interface with two tabs
def build_demo():
    with gr.Blocks(title="CLIP demo") as demo:
        gr.Markdown("# CLIP demo (CS417, Group S5B)")

        with gr.Tab("Classify an image"):
            with gr.Row():
                image_in = gr.Image(type="pil", label="Upload an image")
                with gr.Column():
                    table_out = gr.Dataframe(label="Prediction and confidence (%) for each prompt style")
                    plot_out = gr.Plot(label="Model internals: similarity per class")
            gr.Button("Classify").click(classify, inputs=image_in, outputs=[table_out, plot_out])

        with gr.Tab("Search images"):
            text_in = gr.Textbox(label="Describe an image", placeholder="a dog running on grass")
            gallery_out = gr.Gallery(label="Top-3 matches", columns=3)
            gr.Button("Search").click(search_images, inputs=text_in, outputs=gallery_out)
            text_in.submit(search_images, inputs=text_in, outputs=gallery_out)
    return demo


# Run the demo when this file is started directly: python demo/app.py
if __name__ == "__main__":
    build_demo().launch()
