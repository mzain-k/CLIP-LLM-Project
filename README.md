# CLIP: Zero-Shot Image Classification and Text-to-Image Retrieval

CS417 Semester Project, Fall 2026 | Group S5B | Instructor: Dr. Zirak Khan | NUST Balochistan Campus (NBC)

Paper: **Learning Transferable Visual Models From Natural Language Supervision** (CLIP), Radford et al., ICML 2021 ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020))

## Overview

CLIP learns to connect images and text by training an image encoder and a text encoder together on about 400 million image-caption pairs, so that an image and its own caption end up close together in a shared embedding space. This lets it classify images without training on the target classes (zero-shot) and search images with typed descriptions.

This project tests the pretrained CLIP model on a small dataset of our own. **No model training is involved.**

1. **Prompt comparison:** zero-shot classification of 60 images (dog, cat, car) using two prompt styles: the bare label (`dog`) and `a photo of a dog`.
2. **Text-to-image retrieval:** top-3 search over the same 60 images for 10 typed descriptions, showing successful and unsuccessful matches.
3. **Error analysis:** where the model is least confident, linked to the limitations in the paper.
4. **Gradio demo:** classify an uploaded image and search the dataset with text.

## Team

| Member | Responsibilities |
|---|---|
| Muhammad Zain Khan | Repository, 20 dog images, retrieval notebook and Gradio demo, README, report, slides |
| Muhammad Taha | 20 cat images, dataset loading and prompt comparison notebook |
| Zakir Ullah | 20 car images, error analysis notebook |

## Repository structure

```text
CLIP-LLM-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── dog/                 20 images (dog_01.jpg ... dog_20.jpg)
│   ├── cat/                 20 images (cat_01.jpg ... cat_20.jpg)
│   ├── car/                 20 images (car_01.jpeg ... car_20.jpeg)
│   └── sources.md           where every image came from
├── notebooks/
│   ├── 01_dataset_and_prompts.ipynb   prompt comparison (Taha)
│   ├── 02_retrieval_and_demo.ipynb    retrieval and demo (Zain)
│   └── 03_error_analysis.ipynb        error analysis (Zakir)
├── demo/
│   └── app.py               Gradio demo
├── results/
│   ├── predictions.csv      per-image predictions and confidence, both prompts
│   ├── prompt_accuracy.csv  accuracy per prompt and per class
│   ├── image_embeddings.pt  cached image embeddings (60 x 512)
│   ├── retrieval_results.csv  top-3 results for the 10 descriptions
│   └── error_analysis.md    error counts and failure table
├── report/                  project report
└── slides/                  presentation
```

## How to run

The notebooks are written for **Google Colab** (free tier). Each one starts by cloning this repository, so images and results are available automatically.

1. Open a notebook in Colab (links below), then choose **Runtime > Change runtime type > GPU** (T4 or similar).
2. Run all cells from top to bottom.
3. Run the notebooks in order, because notebook 03 reads files written by notebooks 01 and 02.

| Notebook | Open in Colab |
|---|---|
| 01 Dataset and prompts | [Open](https://colab.research.google.com/github/mzain-k/CLIP-LLM-Project/blob/main/notebooks/01_dataset_and_prompts.ipynb) |
| 02 Retrieval and demo | [Open](https://colab.research.google.com/github/mzain-k/CLIP-LLM-Project/blob/main/notebooks/02_retrieval_and_demo.ipynb) |
| 03 Error analysis | [Open](https://colab.research.google.com/github/mzain-k/CLIP-LLM-Project/blob/main/notebooks/03_error_analysis.ipynb) |

**Notes**
- The repository must be public for the clone cell to work without a token.
- The final cell of each notebook commits results back to GitHub and needs a `GITHUB_TOKEN` secret (Colab key icon, with Notebook access switched on). It can be skipped if you only want to run the experiments.
- Hugging Face may print a warning about unauthenticated requests. This is harmless, because the model is public.

### Gradio demo

The demo has two tabs:
- **Classify:** upload an image and see the predicted class with confidence under both prompt styles, plus a chart of the similarity per class.
- **Search:** type a description and see the top-3 matching images from the dataset.

The tested way to run it is the last cells of `02_retrieval_and_demo.ipynb` in Colab, which write `demo/app.py` and launch it with a public share link. It needs `results/image_embeddings.pt`, which that notebook creates.

### Dependencies

`requirements.txt` lists: torch, torchvision, transformers, pillow, numpy, pandas, matplotlib, scikit-learn, gradio. Colab already includes most of them. If you install into Colab and see a torch/torchvision version conflict, keep Colab's preinstalled torch and torchvision.

## Method

- **Model:** `openai/clip-vit-base-patch32` from the Hugging Face Model Hub (ViT-B/32 image encoder, 512-dimensional embeddings, no access approval needed).
- **Images:** converted to RGB, encoded in batches of 16 with the model in evaluation mode, and L2-normalised.
- **Classification:** similarity is the dot product of unit vectors (cosine similarity), multiplied by CLIP's learned logit scale (about 100), then softmax. The predicted class has the highest probability, which is the confidence.
- **Retrieval:** image embeddings are computed once and cached. A typed description is encoded and compared with all images by cosine similarity, and the top 3 are returned.
- **Success criteria:** a search succeeds when the top-1 image has the expected class (judged at class level). A top-3 hit means any of the three results has the expected class.

## Dataset

60 images from [Unsplash](https://unsplash.com) (Unsplash Licence), 20 per class. In each class, images 17 to 20 are deliberately tricky (12 of 60 images in total). Sources are listed in `data/sources.md`.

| Class | Collected by | Tricky images |
|---|---|---|
| Dog | Muhammad Zain Khan | puppy, partly hidden, low light, far away |
| Cat | Muhammad Taha | kitten, low light, curled up, facing away |
| Car | Zakir Ullah | toy car, cropped, night, rain |

## Results

### Prompt comparison

| Prompt | Overall | Dog | Cat | Car |
|---|---|---|---|---|
| Bare label | 100% (60/60) | 20/20 | 20/20 | 20/20 |
| "a photo of a [class]" | 100% (60/60) | 20/20 | 20/20 | 20/20 |

Accuracy is at its ceiling, because the three classes are very different. We compared confidence instead:

| | Bare label | Template |
|---|---|---|
| Mean confidence (all 60) | 0.9933 | 0.9941 |
| Dog / Cat / Car | 0.9953 / 0.9887 / 0.9960 | 0.9953 / 0.9901 / 0.9969 |

The template gave higher confidence on 38 images, lower on 19, and equal on 3 (mean change +0.0007, paired Wilcoxon p about 0.008). The direction matches the paper's finding that the template helps, but the size is negligible here.

### Retrieval

- 10 of 10 searches returned the expected class at rank 1, and all 30 returned images had the expected class.
- Mean top-1 cosine similarity: 0.279 for the six easy descriptions and 0.268 for the four hard ones.
- Narrowest gap between the first and third result: 0.002 for "a dog partly hidden behind a fence".
- Class-level success can hide image-level misses: for "a cat in a dark room, low light", our own low-light cat image was not in the top 3.

### Error analysis

No image was misclassified and no search failed at rank 1, so we analysed confidence. The two least confident images are tricky ones: `dog_20` (0.945, a small dog far away in a large snowy scene, with a watermark) and `cat_18` (0.959, low light). Tricky images average 0.989 confidence against 0.995 for regular ones.

## Comparison with the paper

| Measure | Paper | This project |
|---|---|---|
| Task | 1000-class ImageNet and 26 other datasets | 3 distinct classes, 60 images |
| Zero-shot accuracy | 76.2% on ImageNet (best model) | 100% (60/60), both templates |
| Gain from "A photo of a {label}." | +1.3 points on ImageNet | 0.0 points in accuracy |

The accuracy values are not directly comparable, because our task is far easier. Perfect accuracy leaves no room for the template to change the result, so our experiment neither confirms nor contradicts the paper's gain.

## Limitations

- Ceiling effect: both prompts score 60/60, so accuracy cannot rank them. A harder, fine-grained class set is needed to measure a real template effect.
- Only 3 visually distinct classes, 20 images each, and 10 descriptions. Retrieval success is judged at class level, which is lenient.
- Softmax confidence is compressed near 1 by the logit scale and the small number of classes.
- One model only (ViT-B/32). The images come from the web, so some may overlap with CLIP's own training data, and `dog_20` carries a watermark.

## AI-use disclosure

An AI assistant (Claude, by Anthropic) was used to explain parts of the paper, to suggest starter code that the group adapted, ran and debugged, and to help prepare the report text and charts from our results. The group collected and labelled the images, ran all notebooks on Colab, fixed the problems recorded in the report's bug diary, and can explain the code.

## References

1. Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML. arXiv:2103.00020.
2. OpenAI. `clip-vit-base-patch32` model card, Hugging Face Model Hub: https://huggingface.co/openai/clip-vit-base-patch32
3. Wolf, T., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020: System Demonstrations.
4. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 32.
5. Abid, A., et al. (2019). *Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild.* arXiv:1906.02569.
6. Images: Unsplash, under the [Unsplash Licence](https://unsplash.com/license).
