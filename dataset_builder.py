"""
dataset_builder.py
------------------------------------------------------------
Unified dataset loading utilities for the "Embedding the Reason" framework.

Provides a `build_dataset()` factory that returns a dict:
    dataset['train']['text']
    dataset['train'][LABEL_KEY_MAPPER[dataset_name]]
    dataset['test']['text']
    dataset['test'][LABEL_KEY_MAPPER[dataset_name]]

and for some datasets (e.g., GoEmotions) includes validation too.

IMPORTANT: Before running, you MUST:
    1. Replace all placeholder paths with your actual dataset locations
    2. Update NUM_CLASSES, LABEL_KEY_MAPPER, and LABEL_CONVERTOR dictionaries
    3. Ensure your dataset files follow the expected format
------------------------------------------------------------
"""
from __future__ import annotations

import os
import re
import json
import random
import tarfile
import urllib.request
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
import torch


# =====================================================================
# TODO: USER CONFIGURATION - Dataset paths
# Replace the following path with your actual data root directory
# =====================================================================
LOCAL_DATA_ROOT = "./data"  # TODO: Replace with your actual data path


# =====================================================================
# TODO: USER CONFIGURATION - Class metadata
# Define the number of classes for each dataset you will use
# =====================================================================
NUM_CLASSES = {
    # TODO: Fill in the number of classes for each dataset
    "AG News": 0,      # TODO: Replace with actual number
    "R8": 0,           # TODO: Replace with actual number
    "R52": 0,          # TODO: Replace with actual number
    "MR": 0,           # TODO: Replace with actual number
    "Ohsumed": 0,      # TODO: Replace with actual number
    "TREC": 0,         # TODO: Replace with actual number
}


# =====================================================================
# TODO: USER CONFIGURATION - Label column names
# Map each dataset to its label column name in the data structure
# =====================================================================
LABEL_KEY_MAPPER = {
    # TODO: Fill in the label column name for each dataset
    "AG News": "label",   # TODO: Replace if different
    "R8": "label",        # TODO: Replace if different
    "R52": "label",       # TODO: Replace if different
    "MR": "label",        # TODO: Replace if different
    "Ohsumed": "label",   # TODO: Replace if different
    "TREC": "label",      # TODO: Replace if different
}


# =====================================================================
# TODO: USER CONFIGURATION - Datasets with predefined test splits
# List datasets that have official test sets
# =====================================================================
HAS_TEST = [
    # TODO: Add dataset names that have test splits
    "AG News",
    "R8",
    "R52",
    "MR",
    "Ohsumed",
    "TREC",
]


# =====================================================================
# TODO: USER CONFIGURATION - Label conversion maps
# Map raw labels (string or int) to integer indices 0..K-1
# This is CRITICAL for proper training
# =====================================================================
LABEL_CONVERTOR = {
    # TODO: Define label mappings for each dataset
    # Example format:
    # "AG News": {
    #     "world": 0,
    #     "sports": 1,
    #     "business": 2,
    #     "sci/tech": 3,
    # },
    
    "AG News": {},   # TODO: Fill with actual mappings
    "R8": {},        # TODO: Fill with actual mappings
    "R52": {},       # TODO: Fill with actual mappings
    "MR": {},        # TODO: Fill with actual mappings
    "Ohsumed": {},   # TODO: Fill with actual mappings
    "TREC": {},      # TODO: Fill with actual mappings
}


# =====================================================================
# Shared helpers
# =====================================================================
def shuffle_texts_and_labels(texts, labels):
    """Shuffle texts and labels while maintaining correspondence."""
    data = list(zip(texts, labels))
    random.shuffle(data)
    shuffled_texts, shuffled_labels = zip(*data)
    return list(shuffled_texts), list(shuffled_labels)


def split_train_dev(texts, labels, dev_size=0.1, random_state=42, dataset_name=None):
    """Split data into training and validation sets."""
    # TODO: Add datasets that need non-stratified split
    if dataset_name in ["R52"]:
        return train_test_split(texts, labels, test_size=dev_size, random_state=random_state)
    return train_test_split(
        texts, labels, test_size=dev_size, 
        random_state=random_state, stratify=labels
    )


# =====================================================================
# TODO: USER CONFIGURATION - External data URLs
# Replace these URLs with your actual data sources if downloading
# =====================================================================
data_name_to_google_drive_url = {
    # TODO: Add Google Drive URLs for datasets that need downloading
    # "dataset_name": "https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing",
}


def get_download_url_from_google_drive_url(google_drive_url):
    """Convert Google Drive share URL to direct download URL."""
    return f'https://drive.google.com/uc?id={google_drive_url.split("/")[5]}&export=download&confirm=t'


# =====================================================================
# TODO: USER CONFIGURATION - Dataset-specific loading functions
# Implement or modify these functions based on your dataset formats
# =====================================================================

def load_generic_text_dataset(train_path, test_path=None, label_col="label"):
    """
    Generic loader for text datasets.
    
    Expected format:
        - Text files with one sample per line
        - Label files with one label per line
        - OR CSV/JSON files with 'text' and 'label' columns
    
    TODO: Modify this function to match your dataset format
    """
    dataset = {
        'train': {'text': [], LABEL_KEY_MAPPER["AG News"]: []},
        'test': {'text': [], LABEL_KEY_MAPPER["AG News"]: []}
    }
    
    # TODO: Implement your data loading logic here
    # Example for text files:
    # with open(train_path, 'r', encoding='utf-8') as f:
    #     texts = f.read().splitlines()
    # with open(label_path, 'r', encoding='utf-8') as f:
    #     labels = [LABEL_CONVERTOR["AG News"][l] for l in f.read().splitlines()]
    
    # Example for CSV:
    # df = pd.read_csv(train_path)
    # texts = df['text'].tolist()
    # labels = [LABEL_CONVERTOR["AG News"][l] for l in df[label_col].tolist()]
    
    raise NotImplementedError(
        "TODO: Implement data loading logic in load_generic_text_dataset() "
        "based on your dataset format"
    )
    
    return dataset


def load_from_huggingface(dataset_path, subset=None):
    """
    Load dataset from HuggingFace Hub or local path.
    
    TODO: Replace dataset_path with your actual HuggingFace dataset name or local path
    """
    from datasets import load_dataset
    
    # TODO: Uncomment and modify the following line
    # ds = load_dataset(dataset_path, subset)
    
    raise NotImplementedError(
        "TODO: Implement HuggingFace dataset loading in load_from_huggingface()"
    )
    
    return ds


# =====================================================================
# TODO: USER CONFIGURATION - Local file paths for each dataset
# Define the paths to your dataset files
# =====================================================================
DATASET_PATHS = {
    # TODO: Define paths for each dataset
    # "AG News": {
    #     "train_text": f"{LOCAL_DATA_ROOT}/AG News/train.txt",
    #     "train_labels": f"{LOCAL_DATA_ROOT}/AG News/train_labels.txt",
    #     "test_text": f"{LOCAL_DATA_ROOT}/AG News/test.txt",
    #     "test_labels": f"{LOCAL_DATA_ROOT}/AG News/test_labels.txt",
    # },
}


# =====================================================================
# Main factory: build_dataset
# =====================================================================
def build_dataset(
    dataset_name: str,
    *,
    text2text_model_usage: bool = False,
    use_prompts: bool = True,
    seed: int = 42,
):
    """
    Returns `dataset` dict exactly like your code expects:
    dataset['train']['text']
    dataset['train'][LABEL_KEY_MAPPER[dataset_name]]
    dataset['test']['text']
    dataset['test'][LABEL_KEY_MAPPER[dataset_name]]
    and for some datasets (e.g., GoEmotions) includes validation too.
    
    IMPORTANT: Fill in missing helpers + LABEL_CONVERTOR from your original file.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # TODO: Implement loading logic for each dataset
    # Example:
    # if dataset_name == "AG News":
    #     paths = DATASET_PATHS[dataset_name]
    #     return load_generic_text_dataset(
    #         paths["train_text"], 
    #         paths["test_text"],
    #         label_col=LABEL_KEY_MAPPER[dataset_name]
    #     )
    
    # elif dataset_name == "R8":
    #     return load_from_huggingface("your_dataset_name")
    
    raise NotImplementedError(
        f"TODO: Implement loading logic for dataset '{dataset_name}' "
        f"in the build_dataset() function"
    )