"""
label_titles.py
------------------------------------------------------------
Centralized label-title mapping for all datasets in your project.

- Provides curated label meanings when known
- Falls back to HuggingFace label names when available
- Otherwise provides dataset-specific placeholders (Class i)

IMPORTANT: Before running, you MUST:
    1. Define label-title mappings for your datasets
    2. Update MANUAL_LABEL_TITLE_MAP registry
    3. Ensure mappings match your LABEL_CONVERTOR in dataset_builder.py
------------------------------------------------------------
"""
from __future__ import annotations
from typing import Dict, Any, Optional


# =====================================================================
# TODO: USER CONFIGURATION - Curated label-title mappings
# Define human-readable names for each class in each dataset
# These names will be used in LLM prompts for better reasoning
# =====================================================================

# AG News label set
AG_NEWS = {
    # TODO: Fill in label names for AG News
    0: "Class 0 — TODO: Add description",
    1: "Class 1 — TODO: Add description",
    2: "Class 2 — TODO: Add description",
    3: "Class 3 — TODO: Add description",
}

# R8 (Reuters-8) label set
R8 = {
    # TODO: Fill in label names for R8
    0: "Class 0 — TODO: Add description",
    1: "Class 1 — TODO: Add description",
    2: "Class 2 — TODO: Add description",
    3: "Class 3 — TODO: Add description",
    4: "Class 4 — TODO: Add description",
    5: "Class 5 — TODO: Add description",
    6: "Class 6 — TODO: Add description",
    7: "Class 7 — TODO: Add description",
}

# R52 label set
R52 = {
    # TODO: Fill in label names for R52 (52 classes)
    # Example:
    # 0: "Class 0 — TODO: Add description",
    # ...
}

# MR (Movie Review) label set
MR = {
    # TODO: Fill in label names for MR
    0: "Class 0 — TODO: Add description",
    1: "Class 1 — TODO: Add description",
}

# Ohsumed label set
OHSUMED = {
    # TODO: Fill in label names for Ohsumed (23 classes)
    # Example:
    # 0: "Class 0 — TODO: Add description",
    # ...
}

# TREC label set
TREC = {
    # TODO: Fill in label names for TREC
    0: "Class 0 — TODO: Add description",
    1: "Class 1 — TODO: Add description",
    2: "Class 2 — TODO: Add description",
    3: "Class 3 — TODO: Add description",
    4: "Class 4 — TODO: Add description",
    5: "Class 5 — TODO: Add description",
}


# =====================================================================
# TODO: USER CONFIGURATION - Manual registry for all datasets
# Map each dataset name to its label-title dictionary
# Use None to fall back to HuggingFace auto-extraction or placeholders
# =====================================================================
MANUAL_LABEL_TITLE_MAP: Dict[str, Optional[Dict[int, str]]] = {
    # TODO: Add your datasets and their label-title mappings
    "AG News": AG_NEWS,
    "R8": R8,
    "R52": None,      # TODO: Replace with R52 dictionary or keep None for auto-extraction
    "MR": MR,
    "Ohsumed": None,  # TODO: Replace with OHSUMED dictionary or keep None for auto-extraction
    "TREC": TREC,
}


# =====================================================================
# HuggingFace auto extraction
# =====================================================================
def _extract_from_hf_features(raw_dataset: Any) -> Optional[Dict[int, str]]:
    """
    Try to extract label names from HuggingFace DatasetDict:
    ds["train"].features["label"].names
    """
    try:
        train_split = raw_dataset.get("train", None)
        if train_split is None:
            return None
        
        features = getattr(train_split, "features", None)
        if features is None:
            return None
        
        if "label" not in features:
            return None
        
        label_feature = features["label"]
        names = getattr(label_feature, "names", None)
        
        if names:
            return {i: str(name) for i, name in enumerate(names)}
    except Exception:
        return None
    
    return None


# =====================================================================
# Dataset-specific placeholders
# =====================================================================
def _placeholder_map(dataset_name: str, num_classes: int) -> Dict[int, str]:
    """
    Make placeholders still informative.
    """
    prefix = dataset_name
    return {i: f"{prefix} — Class {i}" for i in range(num_classes)}


# =====================================================================
# Public API
# =====================================================================
def build_label_title_map(
    dataset_name: str,
    num_classes: int,
    raw_dataset: Any | None = None,
) -> Dict[int, str]:
    """
    Unified label-title resolver.
    
    Priority:
        1) Manual curated mapping (if exists and not None)
        2) HuggingFace auto-extracted label names (if available)
        3) Dataset-specific placeholders
    
    Returns:
        {label_id: full_human_readable_title}
    """
    manual = MANUAL_LABEL_TITLE_MAP.get(dataset_name, None)
    
    # 1) Manual curated mapping
    if isinstance(manual, dict):
        return {i: manual.get(i, f"Class {i}") for i in range(num_classes)}
    
    # 2) HF auto extraction
    if raw_dataset is not None:
        hf_map = _extract_from_hf_features(raw_dataset)
        if hf_map is not None:
            return {i: hf_map.get(i, f"Class {i}") for i in range(num_classes)}
    
    # 3) Placeholder
    return _placeholder_map(dataset_name, num_classes)