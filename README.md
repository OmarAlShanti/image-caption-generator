# Image Caption Generator (VGG16 + LSTM)

A deep learning image captioning model built for my Advanced NLP course (BUAN 6342,
UT Dallas): encode images with a pretrained **VGG16**, decode captions with an
**LSTM**, and evaluate with **BLEU**.

## Why this project

NLP isn't just text classification — this project shows the full sequence-to-sequence
pattern: feature extraction from raw inputs, tokenized caption sequences, an
encoder-decoder architecture, and automated quality evaluation. It's the same
"connect a model to real data and measure it honestly" discipline I bring to
solutions engineering.

## What's in the notebook

1. **Photo data**: images passed through VGG16 (ImageNet weights) → feature vectors
2. **Text data**: captions tokenized, padded to fixed length, indexed
3. **Model**: encoder (image features) + decoder (LSTM generating word-by-word),
   trained with teacher forcing
4. **Evaluation**: BLEU-1..4 scores against ground-truth captions
5. **Inference**: generate a caption for a new image

## Run it

```bash
pip install -r requirements.txt
jupyter notebook image_captioning.ipynb
```

Requires the dataset (public Flickr8k: 8k images + 5 captions each). The notebook
expects `Flickr8k_Dataset/` and `Flickr8k_text/` folders — the first cell documents
where to download them.

## Files

```
├── image_captioning.ipynb   # full pipeline, cell by cell
├── requirements.txt
└── README.md
```

## Skills demonstrated

Python · Keras/TensorFlow · VGG16 transfer learning · LSTM sequence modeling ·
tokenization & sequence padding · BLEU evaluation · end-to-end ML project delivery
