"""
local_training_ollama_w_ablations.py
------------------------------------------------------------
Main training script for the "Embedding the Reason" framework.

Supports two modes:
    RUN_MODE = "baseline_softmax"  -> Standard CE training
    RUN_MODE = "full"              -> Full framework with geometric alignment

Features:
    - Three types of LLM-generated explanations (desc, gold, err)
    - Misclassification-aware masking
    - Adaptive feedback refresh
    - t-SNE visualization
    - Clustering metrics tracking (Silhouette, DBI, CHI)
    - Journal-quality plotting
------------------------------------------------------------
"""
from __future__ import annotations

import os
import json
import time
import hashlib
import inspect
import csv
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# Headless-safe plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

from dataset_builder import build_dataset, LABEL_KEY_MAPPER, NUM_CLASSES
from label_titles import build_label_title_map


# =====================================================================
# TODO: USER CONFIGURATION - Replace the following with your own values
# =====================================================================

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# >>> Select the dataset to train on <<<
# Supported: "ag_news", "R8", "R52", "ohsumed", "MR", "trec", etc.
DATASET_NAME = "REPLACE_WITH_DATASET_NAME"

# >>> Select training mode <<<
RUN_MODE = "full"  # "baseline_softmax" | "full"

# >>> Curriculum / ordering ablation <<<
TRAIN_ORDER_MODE = "none"
CURRICULUM_NUM_BUCKETS = 10
CURRICULUM_SHUFFLE_WITHIN_BUCKET = True
CURRICULUM_RESHUFFLE_EACH_EPOCH = True

# >>> Training schedule <<<
EPOCHS_BASELINE = 16
USE_WARMUP = False
EPOCHS_WARMUP = 4
EPOCHS_MAIN = 16

# >>> Hyperparameters <<<
BATCH_SIZE = 32
LR = 5e-4
WEIGHT_DECAY = 5e-4

# >>> Adaptive feedback <<<
ADAPTIVE_FEEDBACK = True
ADAPTIVE_FEEDBACK_EVERY_N_EPOCHS = 1

# >>> Baseline capacity control <<<
BASELINE_ARCH = "mlp"
BASELINE_MLP_DEPTH = 6
BASELINE_MLP_HIDDEN = 1024
BASELINE_MLP_DROPOUT = 0.1
BASELINE_MLP_USE_LN = True
BASELINE_MLP_RESIDUAL = False
BASELINE_MLP_ACT = "relu"

# >>> Full model dimensions <<<
MAIN_HIDDEN_1 = 512
MAIN_HIDDEN_2 = 512
DROPOUT = 0.1
BRANCH_HIDDEN = 512
BRANCH_DROPOUT = 0.1

ALIGN_TARGET = "h2"
ALIGN_LOSS = "cosine"
ALIGN_NORMALIZE = True

EXPL_TYPES = [
    {"name": "type1_desc_input", "weight": 0.25, "apply": "all"},
    {"name": "type2_rationale_gold", "weight": 0.25, "apply": "all"},
    {"name": "type3_error_feedback", "weight": 0.5, "apply": "misclassified"},
]

# =====================================================================
# TODO: USER CONFIGURATION - Ollama server and models
# =====================================================================
OLLAMA_BASE = "http://localhost:11434"
EMBED_ENDPOINT = f"{OLLAMA_BASE}/api/embeddings"
GEN_ENDPOINT = f"{OLLAMA_BASE}/api/generate"
CHAT_ENDPOINT = f"{OLLAMA_BASE}/api/chat"

# >>> Replace with your local Ollama model names <<<
EMBED_MODEL = "REPLACE_WITH_EMBED_MODEL_NAME"   # e.g., "nomic-embed-text:v1.5"
GEN_MODEL = "REPLACE_WITH_GEN_MODEL_NAME"        # e.g., "Phi3", "llama3.2", "qwen3.5:2b"

# =====================================================================
# TODO: USER CONFIGURATION - Cache and output directories
# =====================================================================
CACHE_DIR = "./cache_ollama_main"
os.makedirs(CACHE_DIR, exist_ok=True)
EMB_CACHE_PATH = os.path.join(CACHE_DIR, "embeddings_cache.jsonl")
GEN_CACHE_PATH = os.path.join(CACHE_DIR, "generations_cache.jsonl")

HTTP_TIMEOUT = 300
MAX_WORKERS = 3
EMBED_BATCH_SIZE = 32

# >>> Generation parameters <<<
GEN_THINKING_ENABLED = False
GEN_REQUIRE_THINKING_SUPPORT = True
GEN_OUTPUT_WHEN_THINKING = "thinking_plus_response"
GEN_MAX_TOKENS_NO_THINK = 256
GEN_MAX_TOKENS_THINK = 1024
GEN_TEMPERATURE = 0.3
GEN_TOP_P = 0.9
GEN_STOP = ["\n\n\n", "###"]
GEN_USE_CHAT_ENDPOINT = True
GEN_FALLBACK_TO_GENERATE = True
GEN_NO_THINK_PROMPT_PREFIX = "/no_think\n"
GEN_THINK_PROMPT_PREFIX = "/think\n"
GEN_RETRIES = 3
GEN_RETRY_SLEEP_SEC = 2.0
GEN_FAILURE_FALLBACK = "prompt_text"
GEN_CACHE_CLEAN_ON_LOAD = True

INVALID_GENERATION_VALUES = {"", "N/A", "NA", "NONE", "NULL", "NAN"}

# =====================================================================
# TODO: USER CONFIGURATION - Output directories for plots and samples
# =====================================================================
LLM_SAMPLE_ENABLED = True
LLM_SAMPLE_N = 8
LLM_SAMPLE_SPLIT = "train"
LLM_SAMPLE_SAVE_DIR = "./llm_output_samples"
LLM_SAMPLE_PRINT_TO_CONSOLE = True
LLM_SAMPLE_SAVE_CSV = True
LLM_SAMPLE_RANDOM_STATE = SEED
os.makedirs(LLM_SAMPLE_SAVE_DIR, exist_ok=True)

TSNE_ENABLED = True
TSNE_SAVE_DIR = "./tsne_plots"
TSNE_DPI = 320
TSNE_MAX_POINTS = 4000
TSNE_PERPLEXITY = 30
TSNE_LEARNING_RATE = "auto"
TSNE_MAX_ITER = 1000
TSNE_RANDOM_STATE = SEED
TSNE_LEGEND_MAX_CLASSES = 40
os.makedirs(TSNE_SAVE_DIR, exist_ok=True)

METRICS_ENABLED = True
METRICS_SAVE_DIR = "./cluster_metrics"
METRICS_DPI = 320
METRICS_MAX_POINTS = 4000
os.makedirs(METRICS_SAVE_DIR, exist_ok=True)

# >>> Plotting style <<<
PLOT_STYLE = "journal"
PLOT_SAVE_PDF = True
PLOT_FONT_FAMILY = "DejaVu Sans"
PLOT_BASE_FONT_SIZE = 11
PLOT_TITLE_FONT_SIZE = 13
PLOT_LABEL_FONT_SIZE = 12
PLOT_LEGEND_FONT_SIZE = 9
PLOT_LINEWIDTH = 2.2
PLOT_MARKER_SIZE = 5
PLOT_SCATTER_SIZE = 14
PLOT_SCATTER_ALPHA = 0.78
PLOT_GRID_ALPHA = 0.22
PLOT_SAVE_SVG = True
PLOT_BACKGROUND = "#fbfaf7"
PLOT_PANEL_BACKGROUND = "#ffffff"
PLOT_ACCENT_COLORS = [
    "#264653", "#2a9d8f", "#e9c46a",
    "#f4a261", "#e76f51", "#6d597a",
]
PLOT_MARKERS = ["o", "s", "^", "D", "P", "X"]


# =====================================================================
# Logger
# =====================================================================
def log(msg: str):
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def count_trainable_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# =====================================================================
# Cache helpers (JSONL)
# =====================================================================
def _hash_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _is_valid_generation_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip()
    if not v:
        return False
    if v.upper() in INVALID_GENERATION_VALUES:
        return False
    return True


def _is_valid_embedding(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(x, (int, float)) for x in value[:10])
    )


def _load_jsonl_to_dict(
    path: str,
    value_validator: Optional[Any] = None,
    cache_name: str = "cache",
) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    if not os.path.exists(path):
        return data
    bad = 0
    invalid_value = 0
    duplicate = 0
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    bad += 1
                    continue
                if "key" not in obj or "value" not in obj:
                    bad += 1
                    continue
                key = obj["key"]
                value = obj["value"]
                if value_validator is not None and not value_validator(value):
                    invalid_value += 1
                    continue
                if key in data:
                    duplicate += 1
                data[key] = value
            except Exception:
                bad += 1
    if bad > 0:
        log(f"[WARN] {cache_name}: {bad} bad/invalid JSONL lines skipped: {path}")
    if invalid_value > 0:
        log(f"[WARN] {cache_name}: {invalid_value} invalid values skipped: {path}")
    if duplicate > 0:
        log(f"[INFO] {cache_name}: {duplicate} duplicate keys collapsed: {path}")
    return data


def _rewrite_jsonl_from_dict(path: str, data: Dict[str, Any]):
    tmp_path = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        for key, value in data.items():
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _append_jsonl(path: str, key: str, value: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def _extract_text_from_prompt(prompt: str, max_chars: int = 500) -> str:
    p = prompt or "  "
    marker = "TEXT: "
    if marker in p:
        tail = p.split(marker, 1)[1]
        for stop_marker in ["\nDESCRIPTION: ", "\nRATIONALE: ", "\nFEEDBACK: "]:
            if stop_marker in tail:
                tail = tail.split(stop_marker, 1)[0]
                break
        text = tail.strip()
        if text:
            return f"Input-focused fallback explanation: {text[:max_chars]}"
    return "Input-focused fallback explanation generated because Ollama did not return a valid response."


def _effective_gen_max_tokens() -> int:
    return int(GEN_MAX_TOKENS_THINK if GEN_THINKING_ENABLED else GEN_MAX_TOKENS_NO_THINK)


def _prepare_generation_prompt(prompt: str) -> str:
    p = (prompt or "").strip()
    if GEN_THINKING_ENABLED:
        prefix = GEN_THINK_PROMPT_PREFIX
    else:
        prefix = GEN_NO_THINK_PROMPT_PREFIX
    if prefix and not p.startswith(prefix.strip()):
        p = prefix + p
    return p


def _extract_thinking_text(js: Dict[str, Any]) -> str:
    if not isinstance(js, dict):
        return ""
    th = js.get("thinking")
    if isinstance(th, str) and th.strip():
        return th.strip()
    msg = js.get("message")
    if isinstance(msg, dict):
        th = msg.get("thinking")
        if isinstance(th, str) and th.strip():
            return th.strip()
    return ""


def _extract_response_text(js: Dict[str, Any]) -> str:
    if not isinstance(js, dict):
        return ""
    out = js.get("response")
    if isinstance(out, str) and out.strip():
        return out.strip()
    msg = js.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def _extract_ollama_text(js: Dict[str, Any]) -> str:
    response = _extract_response_text(js)
    thinking = _extract_thinking_text(js)
    if not GEN_THINKING_ENABLED:
        return response
    mode = str(GEN_OUTPUT_WHEN_THINKING).strip().lower()
    if mode == "response_only":
        return response
    if mode == "thinking_only":
        return thinking
    if mode == "thinking_plus_response":
        if thinking and response:
            return f"THINKING:\n{thinking}\n\nFINAL_RESPONSE:\n{response}"
        return thinking or response
    raise ValueError(f"Unknown GEN_OUTPUT_WHEN_THINKING: {GEN_OUTPUT_WHEN_THINKING}")


def _ollama_debug_summary(js: Optional[Dict[str, Any]]) -> str:
    if not isinstance(js, dict):
        return "no-json"
    response_len = len((js.get("response") or " ")) if isinstance(js.get("response"), str) else 0
    thinking_len = len((js.get("thinking") or " ")) if isinstance(js.get("thinking"), str) else 0
    message = js.get("message") if isinstance(js.get("message"), dict) else {}
    message_len = len((message.get("content") or " ")) if isinstance(message.get("content"), str) else 0
    return (
        f"done={js.get('done')}, done_reason={js.get('done_reason')}, "
        f"response_len={response_len}, message_len={message_len}, thinking_len={thinking_len}, "
        f"eval_count={js.get('eval_count')}, keys={list(js.keys())}"
    )


# =====================================================================
# Ollama client (cached)
# =====================================================================
@dataclass
class OllamaClients:
    embed_model: str = EMBED_MODEL
    gen_model: str = GEN_MODEL

    def __post_init__(self):
        self.session = requests.Session()
        self.cache_lock = Lock()
        self.emb_cache = _load_jsonl_to_dict(
            EMB_CACHE_PATH,
            value_validator=_is_valid_embedding,
            cache_name="embedding cache",
        )
        self.gen_cache = _load_jsonl_to_dict(
            GEN_CACHE_PATH,
            value_validator=_is_valid_generation_text,
            cache_name="generation cache",
        )
        if GEN_CACHE_CLEAN_ON_LOAD and os.path.exists(GEN_CACHE_PATH):
            _rewrite_jsonl_from_dict(GEN_CACHE_PATH, self.gen_cache)
            log(f"[INFO] Cleaned generation cache written back: {GEN_CACHE_PATH}")
        log(f"Loaded caches: emb={len(self.emb_cache)} gen={len(self.gen_cache)}")
        if GEN_THINKING_ENABLED and GEN_REQUIRE_THINKING_SUPPORT:
            self.assert_thinking_supported()

    def assert_thinking_supported(self):
        options = {
            "num_predict": min(256, _effective_gen_max_tokens()),
            "temperature": 0.1,
            "top_p": 0.9,
        }
        test_prompt = (
            f"{GEN_THINK_PROMPT_PREFIX}Think briefly, then answer with exactly one word: OK"
            if GEN_THINK_PROMPT_PREFIX
            else "Think briefly, then answer with exactly one word: OK"
        )
        errors = []
        payload = {
            "model": self.gen_model,
            "messages": [{"role": "user", "content": test_prompt}],
            "stream": False,
            "think": True,
            "options": options,
        }
        try:
            js = self._post_ollama_json(CHAT_ENDPOINT, payload)
            thinking = _extract_thinking_text(js)
            if thinking:
                log(f"[INFO] Thinking support confirmed for model '{self.gen_model}' via /api/chat.")
                return
            errors.append("/api/chat returned no thinking field: " + _ollama_debug_summary(js))
        except Exception as e:
            errors.append(f"/api/chat test failed: {e}")

        if GEN_FALLBACK_TO_GENERATE:
            payload = {
                "model": self.gen_model,
                "prompt": test_prompt,
                "stream": False,
                "think": True,
                "options": options,
            }
            try:
                js = self._post_ollama_json(GEN_ENDPOINT, payload)
                thinking = _extract_thinking_text(js)
                if thinking:
                    log(f"[INFO] Thinking support confirmed for model '{self.gen_model}' via /api/generate.")
                    return
                errors.append("/api/generate returned no thinking field: " + _ollama_debug_summary(js))
            except Exception as e:
                errors.append(f"/api/generate test failed: {e}")

        raise RuntimeError(
            "GEN_THINKING_ENABLED=True, but the selected Ollama model does not appear "
            f"to expose a thinking field: model='{self.gen_model}'.\n"
            "Use a reasoning model that supports thinking, or set GEN_THINKING_ENABLED=False.\n"
            + "\n".join(errors)
        )

    def get_embedding_single(self, text: str) -> List[float]:
        text = (text or "").strip() or " "
        key = _hash_key(f"emb::{self.embed_model}::{text}")
        if key in self.emb_cache:
            return self.emb_cache[key]
        payload = {"model": self.embed_model, "prompt": text}
        r = self.session.post(EMBED_ENDPOINT, json=payload, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        emb = r.json()["embedding"]
        self.emb_cache[key] = emb
        _append_jsonl(EMB_CACHE_PATH, key, emb)
        return emb

    def get_embedding_batch(self, texts: List[str]) -> List[List[float]]:
        norm_texts = [(t or "").strip() or " " for t in texts]
        keys = [_hash_key(f"emb::{self.embed_model}::{t}") for t in norm_texts]
        if all(k in self.emb_cache for k in keys):
            return [self.emb_cache[k] for k in keys]
        batch_payloads = [
            {"model": self.embed_model, "prompt": norm_texts},
            {"model": self.embed_model, "input": norm_texts},
        ]
        for bp in batch_payloads:
            try:
                r = self.session.post(EMBED_ENDPOINT, json=bp, timeout=HTTP_TIMEOUT)
                if r.status_code >= 400:
                    continue
                js = r.json()
                if "embeddings" in js and isinstance(js["embeddings"], list):
                    embs = js["embeddings"]
                    for k, e in zip(keys, embs):
                        if k not in self.emb_cache:
                            self.emb_cache[k] = e
                            _append_jsonl(EMB_CACHE_PATH, k, e)
                    return embs
            except Exception:
                pass
        return [self.get_embedding_single(t) for t in norm_texts]

    def _post_ollama_json(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        r = self.session.post(endpoint, json=payload, timeout=HTTP_TIMEOUT)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def _generate_once_chat(
        self, prompt_for_model: str, options: Dict[str, Any]
    ) -> Tuple[str, Dict[str, Any]]:
        payload = {
            "model": self.gen_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Follow the user instruction exactly. Keep the final answer concise. "
                        "If thinking is enabled, keep reasoning brief and then provide the final answer."
                    ),
                },
                {"role": "user", "content": prompt_for_model},
            ],
            "stream": False,
            "options": options,
        }
        payload["think"] = bool(GEN_THINKING_ENABLED)
        js = self._post_ollama_json(CHAT_ENDPOINT, payload)
        return _extract_ollama_text(js), js

    def _generate_once_generate(
        self, prompt_for_model: str, options: Dict[str, Any]
    ) -> Tuple[str, Dict[str, Any]]:
        payload = {
            "model": self.gen_model,
            "prompt": prompt_for_model,
            "stream": False,
            "options": options,
        }
        payload["think"] = bool(GEN_THINKING_ENABLED)
        js = self._post_ollama_json(GEN_ENDPOINT, payload)
        return _extract_ollama_text(js), js

    def generate_text(self, prompt: str) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Empty prompt was passed to generate_text().")
        prompt_for_model = _prepare_generation_prompt(prompt)

        key = _hash_key(
            f"gen::{self.gen_model}::"
            f"thinking_enabled={GEN_THINKING_ENABLED}::"
            f"thinking_output={GEN_OUTPUT_WHEN_THINKING}::"
            f"chat={GEN_USE_CHAT_ENDPOINT}::"
            f"max={_effective_gen_max_tokens()}::"
            f"temp={GEN_TEMPERATURE}::"
            f"top_p={GEN_TOP_P}::"
            f"prompt={prompt}"
        )
        with self.cache_lock:
            cached = self.gen_cache.get(key)
        if _is_valid_generation_text(cached):
            return cached

        options = {
            "num_predict": _effective_gen_max_tokens(),
            "temperature": GEN_TEMPERATURE,
            "top_p": GEN_TOP_P,
        }
        if GEN_STOP:
            options["stop"] = GEN_STOP

        last_error = None
        last_json = None
        for attempt in range(1, GEN_RETRIES + 1):
            try:
                if GEN_USE_CHAT_ENDPOINT:
                    out, js = self._generate_once_chat(prompt_for_model, options)
                else:
                    out, js = self._generate_once_generate(prompt_for_model, options)
                last_json = js
                if _is_valid_generation_text(out):
                    with self.cache_lock:
                        self.gen_cache[key] = out
                        _append_jsonl(GEN_CACHE_PATH, key, out)
                    return out
                if GEN_FALLBACK_TO_GENERATE and GEN_USE_CHAT_ENDPOINT:
                    out2, js2 = self._generate_once_generate(prompt_for_model, options)
                    last_json = js2
                    if _is_valid_generation_text(out2):
                        with self.cache_lock:
                            self.gen_cache[key] = out2
                            _append_jsonl(GEN_CACHE_PATH, key, out2)
                        return out2
                last_error = RuntimeError(
                    "Empty/invalid Ollama final answer. "
                    + _ollama_debug_summary(last_json)
                    + ". This usually means the model spent all tokens in `thinking`; "
                    + "try GEN_THINKING_ENABLED=False, increase GEN_MAX_TOKENS_THINK, "
                    + "or use a non-reasoning model such as llama3.2."
                )
                log(f"[WARN] generate attempt {attempt}/{GEN_RETRIES}: {last_error}")
            except Exception as e:
                last_error = e
                log(f"[WARN] generate attempt {attempt}/{GEN_RETRIES} exception: {e}")
            if attempt < GEN_RETRIES:
                time.sleep(GEN_RETRY_SLEEP_SEC * attempt)

        raise RuntimeError(
            "Ollama generation failed after retries. "
            f"Last error: {last_error}. Last JSON preview: {str(last_json)[:500]}"
        )


# =====================================================================
# Dataset normalization
# =====================================================================
def normalize_dataset(raw_ds: Any, dataset_name: str) -> Dict[str, Dict[str, List[Any]]]:
    label_key = LABEL_KEY_MAPPER.get(dataset_name, "label")

    def _extract(split_obj) -> Dict[str, List[Any]]:
        if isinstance(split_obj, dict):
            text_list = split_obj.get("text") or split_obj.get("sentence") or split_obj.get("content")
            y_list = split_obj.get(label_key) or split_obj.get("label")
            if text_list is None or y_list is None:
                raise ValueError(
                    f"Split dict missing keys. Need text + {label_key}/label."
                )
            return {"text": list(text_list), "label": list(y_list)}

        for tk in ["text", "sentence", "content", "review", "question"]:
            if tk in split_obj.column_names:
                text_col = tk
                break
        else:
            raise ValueError(f"Cannot find a text column in HF split columns: {split_obj.column_names}")

        if label_key in split_obj.column_names:
            lk = label_key
        elif "label" in split_obj.column_names:
            lk = "label"
        else:
            raise ValueError(f"Cannot find label column in {split_obj.column_names}")

        return {"text": split_obj[text_col], "label": split_obj[lk]}

    out = {}
    keys = list(raw_ds.keys()) if hasattr(raw_ds, "keys") else []
    for split in ["train", "validation", "test"]:
        if split in keys:
            out[split] = _extract(raw_ds[split])

    if "train" not in out:
        raise ValueError("No 'train' split found after normalization.")
    return out


# =====================================================================
# Prompts
# =====================================================================
def prompt_desc_input(text: str) -> str:
    return (
        "Write a concise description of the input text in 2 short sentences. "
        "Max 40 words total. Do not add extra facts.\n\n"
        f"TEXT: {text}\n"
        "DESCRIPTION:"
    )


def prompt_rationale_gold(
    text: str, gold_label_id: int, label_title_map: Dict[int, str]
) -> str:
    label_title = label_title_map.get(gold_label_id, f"Class {gold_label_id}")
    return (
        "Explain why the text belongs to the class in 2 short sentences. "
        "Max 50 words total. Use only evidence from the text.\n\n"
        f"CLASS: {label_title}\n"
        f"TEXT: {text}\n"
        "RATIONALE:"
    )


def prompt_error_feedback(
    text: str,
    pred_label_id: int,
    gold_label_id: int,
    label_title_map: Dict[int, str],
) -> str:
    pred_title = label_title_map.get(pred_label_id, f"Class {pred_label_id}")
    gold_title = label_title_map.get(gold_label_id, f"Class {gold_label_id}")
    return (
        "The model predicted the wrong class. Provide corrective feedback in 2-3 short sentences. "
        "Max 60 words. First say why the predicted class is unsupported by the text; "
        "then mention cues that support the correct class. Use only evidence from the text.\n\n"
        f"PREDICTED_CLASS: {pred_title}\n"
        f"CORRECT_CLASS: {gold_title}\n"
        f"TEXT: {text}\n"
        "FEEDBACK:"
    )


def build_prompts_for_type(
    type_name: str,
    texts: List[str],
    y: np.ndarray,
    label_title_map: Dict[int, str],
    pred_labels: Optional[np.ndarray] = None,
) -> List[str]:
    if type_name == "type1_desc_input":
        return [prompt_desc_input(t) for t in texts]
    if type_name == "type2_rationale_gold":
        return [prompt_rationale_gold(t, int(lbl), label_title_map) for t, lbl in zip(texts, y)]
    if type_name == "type3_error_feedback":
        if pred_labels is None:
            raise ValueError("type3_error_feedback requires pred_labels.")
        return [
            prompt_error_feedback(t, int(p), int(g), label_title_map)
            for t, p, g in zip(texts, pred_labels, y)
        ]
    raise ValueError(f"Unknown explanation type: {type_name}")


# =====================================================================
# Embedding + Generation helpers
# =====================================================================
def embed_texts(clients: OllamaClients, texts: List[str]) -> np.ndarray:
    N = len(texts)
    log(f"▶ Embedding texts (N={N}, batch={EMBED_BATCH_SIZE})")
    embs: List[List[float]] = []
    for start in range(0, N, EMBED_BATCH_SIZE):
        chunk = texts[start: start + EMBED_BATCH_SIZE]
        t0 = time.perf_counter()
        part = clients.get_embedding_batch(chunk)
        embs.extend(part)
        log(f"  emb {min(start + EMBED_BATCH_SIZE, N)}/{N} time={time.perf_counter() - t0:.2f}s")
    arr = np.array(embs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Embedding returned non-2D array: shape={arr.shape}")
    return arr


def generate_texts_parallel(clients: OllamaClients, prompts: List[str]) -> List[str]:
    N = len(prompts)
    outs = [""] * N
    log(f"▶ Generating texts (N={N}, workers={MAX_WORKERS})")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(clients.generate_text, prompts[i]): i for i in range(N)}
        done = 0
        for fu in as_completed(futures):
            i = futures[fu]
            try:
                outs[i] = fu.result()
            except Exception as e:
                if GEN_FAILURE_FALLBACK == "raise":
                    raise
                outs[i] = _extract_text_from_prompt(prompts[i])
                log(f"[WARN] gen failed idx={i}; using non-cached fallback text. Reason: {e}")
            done += 1
            if done % 50 == 0 or done == N:
                log(f"  gen progress {done}/{N}")
    return outs


def align_dim(x: np.ndarray, target_dim: int) -> np.ndarray:
    if x.shape[1] == target_dim:
        return x
    log(f"[WARN] dim mismatch {x.shape[1]} -> align to {target_dim}")
    if x.shape[1] < target_dim:
        pad = np.zeros((x.shape[0], target_dim - x.shape[1]), dtype=np.float32)
        return np.concatenate([x, pad], axis=1)
    return x[:, :target_dim].copy()


# =====================================================================
# Curriculum / ordering
# =====================================================================
def _word_count(text: str) -> int:
    return len((text or "").strip().split())


def _complexity_score(text: str) -> float:
    s = (text or " ").strip()
    if not s:
        return 0.0
    wc = _word_count(s)
    char_len = len(s)
    avg_word_len = char_len / max(1, wc)
    punct = sum(1 for ch in s if ch in ",;:()[]{} '\"")
    digits = sum(1 for ch in s if ch.isdigit())
    markers = [
        "because", "although", "however", "therefore",
        "while", "whereas", "since", "but", "and", "or",
    ]
    marker_hits = sum(s.lower().count(m) for m in markers)
    return (
        0.35 * wc
        + 0.20 * avg_word_len
        + 0.20 * punct
        + 0.10 * digits
        + 0.15 * marker_hits
    )


def build_train_order_indices(
    texts: List[str],
    mode: str,
    epoch: int,
) -> np.ndarray:
    N = len(texts)
    idx = np.arange(N)
    if mode == "none":
        return idx

    if "length" in mode:
        scores = np.array([_word_count(t) for t in texts], dtype=np.float32)
    elif "complexity" in mode:
        scores = np.array([_complexity_score(t) for t in texts], dtype=np.float32)
    else:
        raise ValueError(f"Unknown TRAIN_ORDER_MODE: {mode}")

    asc = mode.endswith("_asc")
    desc = mode.endswith("_desc")

    if mode.startswith("bucket_"):
        order = np.argsort(scores) if asc else np.argsort(-scores)
        buckets = np.array_split(order, CURRICULUM_NUM_BUCKETS)
        rng = np.random.RandomState(SEED + (epoch if CURRICULUM_RESHUFFLE_EACH_EPOCH else 0))
        out = []
        for b in buckets:
            b = b.copy()
            if CURRICULUM_SHUFFLE_WITHIN_BUCKET:
                rng.shuffle(b)
            out.append(b)
        return np.concatenate(out, axis=0)

    if asc:
        return np.argsort(scores)
    if desc:
        return np.argsort(-scores)
    raise ValueError(f"Invalid TRAIN_ORDER_MODE: {mode}")


class FixedOrderSampler(Sampler[int]):
    def __init__(self, indices: np.ndarray):
        self.indices = indices.astype(np.int64)

    def __iter__(self):
        return iter(self.indices.tolist())

    def __len__(self):
        return int(self.indices.shape[0])


# =====================================================================
# Journal-style plotting + LLM sample inspection
# =====================================================================
def setup_journal_plot_style():
    if PLOT_STYLE != "journal":
        return
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": max(TSNE_DPI, METRICS_DPI),
        "font.family": PLOT_FONT_FAMILY,
        "font.size": PLOT_BASE_FONT_SIZE,
        "axes.titlesize": PLOT_TITLE_FONT_SIZE,
        "axes.labelsize": PLOT_LABEL_FONT_SIZE,
        "legend.fontsize": PLOT_LEGEND_FONT_SIZE,
        "xtick.labelsize": PLOT_BASE_FONT_SIZE,
        "ytick.labelsize": PLOT_BASE_FONT_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.6,
        "grid.alpha": PLOT_GRID_ALPHA,
        "lines.linewidth": PLOT_LINEWIDTH,
        "lines.markersize": PLOT_MARKER_SIZE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "figure.facecolor": PLOT_BACKGROUND,
        "axes.facecolor": PLOT_PANEL_BACKGROUND,
        "axes.edgecolor": "#303030",
        "text.color": "#202020",
        "axes.labelcolor": "#202020",
        "xtick.color": "#303030",
        "ytick.color": "#303030",
    })


def _save_pdf_copy(fig: plt.Figure, out_path: str):
    if not PLOT_SAVE_PDF:
        return
    root, _ = os.path.splitext(out_path)
    pdf_path = root + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    log(f"✅ Saved PDF copy: {pdf_path}")


def _save_svg_copy(fig: plt.Figure, out_path: str):
    if not PLOT_SAVE_SVG:
        return
    root, _ = os.path.splitext(out_path)
    svg_path = root + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    log(f"✅ Saved SVG copy: {svg_path}")


def build_llm_sample_indices(n_items: int, n_samples: int, seed: int) -> np.ndarray:
    if n_items <= 0:
        return np.array([], dtype=np.int64)
    n = int(min(max(1, n_samples), 9, n_items))
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n_items, size=n, replace=False)).astype(np.int64)


def save_and_print_llm_output_samples(
    type_name: str,
    texts: List[str],
    y: np.ndarray,
    prompts: List[str],
    outputs: List[str],
    label_title_map: Dict[int, str],
    sample_indices: np.ndarray,
    pred_labels: Optional[np.ndarray] = None,
):
    if not LLM_SAMPLE_ENABLED or sample_indices.size == 0:
        return

    os.makedirs(LLM_SAMPLE_SAVE_DIR, exist_ok=True)
    safe_type = type_name.replace("/", " ").replace(" ", "_")
    jsonl_path = os.path.join(LLM_SAMPLE_SAVE_DIR, f"{DATASET_NAME}_{safe_type}_samples.jsonl")
    csv_path = os.path.join(LLM_SAMPLE_SAVE_DIR, f"{DATASET_NAME}_{safe_type}_samples.csv")
    md_path = os.path.join(LLM_SAMPLE_SAVE_DIR, f"{DATASET_NAME}_{safe_type}_samples.md")

    records = []
    for rank, idx in enumerate(sample_indices.tolist(), start=1):
        gold_id = int(y[idx])
        rec = {
            "rank": rank,
            "index": int(idx),
            "dataset": DATASET_NAME,
            "split": LLM_SAMPLE_SPLIT,
            "explanation_type": type_name,
            "gold_label_id": gold_id,
            "gold_label_title": label_title_map.get(gold_id, f"Class {gold_id}"),
            "input_text": texts[idx],
            "prompt": prompts[idx],
            "llm_output": outputs[idx],
        }
        if pred_labels is not None:
            pred_id = int(pred_labels[idx])
            rec["pred_label_id"] = pred_id
            rec["pred_label_title"] = label_title_map.get(pred_id, f"Class {pred_id}")
        records.append(rec)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if LLM_SAMPLE_SAVE_CSV and records:
        fieldnames = sorted({k for rec in records for k in rec.keys()})
        preferred = [
            "rank", "index", "dataset", "split", "explanation_type",
            "gold_label_id", "gold_label_title", "pred_label_id", "pred_label_title",
            "input_text", "prompt", "llm_output",
        ]
        fieldnames = [x for x in preferred if x in fieldnames] + [
            x for x in fieldnames if x not in preferred
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(rec)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# LLM output samples: {DATASET_NAME} / {type_name}\n\n")
        f.write(f"Generated at: {datetime.now().isoformat(timespec='seconds')}\n\n")
        for rec in records:
            f.write(f"## Sample {rec['rank']} | index={rec['index']}\n\n")
            f.write(f"**Gold label:** {rec['gold_label_id']} - {rec['gold_label_title']}\n\n")
            if "pred_label_id" in rec:
                f.write(f"**Predicted label:** {rec['pred_label_id']} - {rec['pred_label_title']}\n\n")
            f.write("**Input text**\n\n")
            f.write(f"> {rec['input_text']}\n\n")
            f.write("**Prompt**\n\n")
            f.write("```text\n" + rec["prompt"] + "\n```\n\n")
            f.write("**LLM output**\n\n")
            f.write("```text\n" + rec["llm_output"] + "\n```\n\n")

    log(f"✅ Saved LLM sample outputs: {jsonl_path}")
    if LLM_SAMPLE_SAVE_CSV:
        log(f"✅ Saved LLM sample table: {csv_path}")
    log(f"✅ Saved readable LLM sample report: {md_path}")

    if LLM_SAMPLE_PRINT_TO_CONSOLE:
        log(f"\n===== LLM OUTPUT SAMPLES | {type_name} | n={len(records)} =====")
        for rec in records:
            log(
                f"[sample {rec['rank']}] idx={rec['index']} | "
                f"gold={rec['gold_label_id']}:{rec['gold_label_title']} "
            )
            print("INPUT: ", rec["input_text"][:500], flush=True)
            print("LLM_OUTPUT: ", rec["llm_output"][:700], flush=True)
            print("-" * 90, flush=True)


# =====================================================================
# t-SNE + metrics helpers
# =====================================================================
def _subsample(
    X: np.ndarray, y: np.ndarray, max_points: Optional[int], seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    if max_points is None or X.shape[0] <= max_points:
        return X, y
    rng = np.random.RandomState(seed)
    sel = rng.choice(X.shape[0], size=max_points, replace=False)
    return X[sel], y[sel]


def _make_tsne(perplexity: int) -> TSNE:
    sig = inspect.signature(TSNE.__init__)
    kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        learning_rate=TSNE_LEARNING_RATE,
        init="pca",
        random_state=TSNE_RANDOM_STATE,
        verbose=1,
    )
    if "n_iter" in sig.parameters:
        kwargs["n_iter"] = TSNE_MAX_ITER
    elif "max_iter" in sig.parameters:
        kwargs["max_iter"] = TSNE_MAX_ITER
    return TSNE(**kwargs)


def _get_discrete_cmap(num_classes: int) -> ListedColormap:
    palettes = []
    for name in ["tab20", "tab20b", "tab20c", "Set3", "Paired", "Accent"]:
        try:
            palettes.append(plt.get_cmap(name).colors)
        except Exception:
            pass
    if not palettes:
        colors = plt.get_cmap("hsv")(np.linspace(0, 1, num_classes, endpoint=False))
        return ListedColormap(colors)
    flat = np.vstack([np.array(p) for p in palettes])
    if flat.shape[0] < num_classes:
        extra = plt.get_cmap("hsv")(np.linspace(0, 1, num_classes - flat.shape[0], endpoint=False))
        flat = np.vstack([flat, extra[:, :3]])
    return ListedColormap(flat[:num_classes])


@torch.no_grad()
def extract_classifier_representations(
    model: nn.Module, e_text: np.ndarray, batch_size: int = 2048
) -> np.ndarray:
    model.eval()
    reps = []
    for start in range(0, e_text.shape[0], batch_size):
        xb = torch.from_numpy(e_text[start: start + batch_size]).float().to(DEVICE)
        if isinstance(model, FullModel):
            _, _, h2 = model.forward_main(xb)
            reps.append(h2.cpu().numpy())
        else:
            reps.append(xb.cpu().numpy())
    return np.concatenate(reps, axis=0)


def compute_cluster_metrics(reps: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    reps_s, y_s = _subsample(reps, y, METRICS_MAX_POINTS, seed=SEED)
    uniq = np.unique(y_s)
    if uniq.size < 2:
        return {
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }
    try:
        sil = float(silhouette_score(reps_s, y_s, metric="euclidean"))
    except Exception:
        sil = float("nan")
    try:
        db = float(davies_bouldin_score(reps_s, y_s))
    except Exception:
        db = float("nan")
    try:
        ch = float(calinski_harabasz_score(reps_s, y_s))
    except Exception:
        ch = float("nan")
    return {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch}


def save_metrics_curve(history: Dict[str, List[float]], out_path: str, title: str):
    setup_journal_plot_style()
    valid_items = {k: vals for k, vals in history.items() if len(vals) > 0}
    if not valid_items:
        log("[WARN] No metric history to plot.")
        return

    epochs = np.arange(1, len(next(iter(valid_items.values()))) + 1)
    metric_names = {
        "silhouette": "Silhouette ↑",
        "davies_bouldin": "Davies-Bouldin ↓",
        "calinski_harabasz": "Calinski-Harabasz ↑",
    }
    n_panels = len(valid_items)
    fig, axes = plt.subplots(n_panels, 1, figsize=(7.2, 2.45 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]

    for ax, (k, vals) in zip(axes, valid_items.items()):
        vals_arr = np.array(vals, dtype=np.float64)
        color = PLOT_ACCENT_COLORS[list(valid_items.keys()).index(k) % len(PLOT_ACCENT_COLORS)]
        marker = PLOT_MARKERS[list(valid_items.keys()).index(k) % len(PLOT_MARKERS)]
        ax.plot(
            epochs,
            vals_arr,
            marker=marker,
            linewidth=PLOT_LINEWIDTH,
            markersize=PLOT_MARKER_SIZE,
            color=color,
        )
        ax.fill_between(epochs, vals_arr, vals_arr.min(), color=color, alpha=0.08)
        ax.set_ylabel(metric_names.get(k, k))
        ax.grid(True, axis="y")
        ax.margins(x=0.02)

    axes[-1].set_xlabel("Epoch")
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=METRICS_DPI, bbox_inches="tight")
    _save_pdf_copy(fig, out_path)
    _save_svg_copy(fig, out_path)
    plt.close(fig)
    log(f"✅ Saved metrics curve: {out_path}")


def save_tsne_plot_discrete(
    Z2: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    title: str,
    out_path: str,
    label_title_map: Optional[Dict[int, str]] = None,
):
    setup_journal_plot_style()
    cmap = _get_discrete_cmap(num_classes)
    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    if num_classes <= TSNE_LEGEND_MAX_CLASSES:
        handles = []
        for cid in range(num_classes):
            mask = y == cid
            if not np.any(mask):
                continue
            ax.scatter(
                Z2[mask, 0],
                Z2[mask, 1],
                s=PLOT_SCATTER_SIZE,
                alpha=PLOT_SCATTER_ALPHA,
                color=cmap(cid),
                edgecolors="none",
                rasterized=True,
            )
            label = str(cid)
            if label_title_map is not None and cid in label_title_map:
                label = f"{cid}: {label_title_map[cid]}"
            handles.append(mpatches.Patch(color=cmap(cid), label=label))
        ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            title="Classes",
            borderaxespad=0.0,
        )
    else:
        sc = ax.scatter(
            Z2[:, 0],
            Z2[:, 1],
            c=y,
            s=PLOT_SCATTER_SIZE,
            alpha=PLOT_SCATTER_ALPHA,
            cmap=cmap,
            vmin=0,
            vmax=num_classes - 1,
            edgecolors="none",
            rasterized=True,
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Class ID")

    ax.set_title(title, pad=10)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.grid(True, alpha=PLOT_GRID_ALPHA)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(0.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=TSNE_DPI, bbox_inches="tight")
    _save_pdf_copy(fig, out_path)
    _save_svg_copy(fig, out_path)
    plt.close(fig)
    log(f"✅ Saved t-SNE plot: {out_path}")


def maybe_save_tsne_for_split(
    model: nn.Module,
    e_text: np.ndarray,
    y: np.ndarray,
    split_name: str,
    num_classes: int,
    label_title_map: Optional[Dict[int, str]] = None,
):
    if not TSNE_ENABLED:
        return
    reps = extract_classifier_representations(model, e_text)
    reps_s, y_s = _subsample(reps, y, TSNE_MAX_POINTS, seed=SEED)
    perplex = int(TSNE_PERPLEXITY)
    if reps_s.shape[0] <= perplex:
        perplex = max(5, reps_s.shape[0] // 3)
        perplex = min(perplex, max(2, reps_s.shape[0] - 1))
        log(f"[WARN] Adjusted t-SNE perplexity to {perplex} due to small sample size.")
    log(f"▶ t-SNE: fitting on N={reps_s.shape[0]} dim={reps_s.shape[1]} perplexity={perplex}")
    tsne = _make_tsne(perplexity=perplex)
    Z2 = tsne.fit_transform(reps_s)
    title = f"t-SNE of classifier representations ({split_name} split)"
    out_path = os.path.join(TSNE_SAVE_DIR, f"tsne_{split_name}.png")
    save_tsne_plot_discrete(Z2, y_s, num_classes, title, out_path, label_title_map=label_title_map)


# =====================================================================
# Datasets
# =====================================================================
class SimpleTextDataset(Dataset):
    def __init__(self, e_text: np.ndarray, y: np.ndarray):
        self.e_text = torch.from_numpy(e_text).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return {"e_text": self.e_text[idx], "y": self.y[idx]}


class MultiBranchDataset(Dataset):
    def __init__(
        self,
        e_text: np.ndarray,
        y: np.ndarray,
        e_expl_map: Dict[str, Optional[np.ndarray]],
        expl_type_names: List[str],
    ):
        self.e_text = torch.from_numpy(e_text).float()
        self.y = torch.from_numpy(y).long()
        self.expl_type_names = expl_type_names
        self.e_expl_tensors: Dict[str, Optional[torch.Tensor]] = {}
        for name in expl_type_names:
            arr = e_expl_map.get(name)
            self.e_expl_tensors[name] = None if arr is None else torch.from_numpy(arr).float()

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        out = {"e_text": self.e_text[idx], "y": self.y[idx]}
        for name in self.expl_type_names:
            ten = self.e_expl_tensors[name]
            out[name] = torch.zeros_like(self.e_text[idx]) if ten is None else ten[idx]
        return out

    def update_branch(self, branch_name: str, new_array: np.ndarray):
        if branch_name not in self.e_expl_tensors:
            raise ValueError(f"Branch '{branch_name}' not found in dataset.")
        self.e_expl_tensors[branch_name] = torch.from_numpy(new_array).float()


# =====================================================================
# Models
# =====================================================================
class SoftmaxBaselineLinear(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, e_text: torch.Tensor) -> torch.Tensor:
        return self.fc(e_text)


class SoftmaxBaselineMLP(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        if BASELINE_MLP_ACT == "gelu":
            act = nn.GELU()
        else:
            act = nn.ReLU()

        layers: List[nn.Module] = []
        in_dim = dim
        for _ in range(max(1, int(BASELINE_MLP_DEPTH))):
            layers.append(nn.Linear(in_dim, int(BASELINE_MLP_HIDDEN)))
            if BASELINE_MLP_USE_LN:
                layers.append(nn.LayerNorm(int(BASELINE_MLP_HIDDEN)))
            layers.append(act)
            if BASELINE_MLP_DROPOUT > 0:
                layers.append(nn.Dropout(float(BASELINE_MLP_DROPOUT)))
            in_dim = int(BASELINE_MLP_HIDDEN)

        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(in_dim, num_classes)
        self.use_residual = bool(BASELINE_MLP_RESIDUAL)
        if self.use_residual and dim != int(BASELINE_MLP_HIDDEN):
            self.proj = nn.Linear(dim, int(BASELINE_MLP_HIDDEN))
        else:
            self.proj = None

    def forward(self, e_text: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            skip = self.proj(e_text) if self.proj is not None else e_text
            h = self.mlp(e_text)
            if h.shape[-1] == skip.shape[-1]:
                h = h + skip
            return self.out(h)
        else:
            return self.out(self.mlp(e_text))


class MainBackbone(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.nn1 = nn.Sequential(
            nn.Linear(dim, MAIN_HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(MAIN_HIDDEN_1, dim),
        )
        self.ln1 = nn.LayerNorm(dim)
        self.nn2 = nn.Sequential(
            nn.Linear(dim, MAIN_HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(MAIN_HIDDEN_2, dim),
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = self.ln1(e_text + self.nn1(e_text))
        h2 = self.ln2(h1 + self.nn2(h1))
        return h1, h2


class ClassifierHead(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExplBranch(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, BRANCH_HIDDEN),
            nn.ReLU(),
            nn.Dropout(BRANCH_DROPOUT),
            nn.Linear(BRANCH_HIDDEN, dim),
        )
        self.ln = nn.LayerNorm(dim)

    def forward(self, e_expl: torch.Tensor) -> torch.Tensor:
        return self.ln(e_expl + self.net(e_expl))


class FullModel(nn.Module):
    def __init__(self, dim: int, num_classes: int, expl_type_names: List[str]):
        super().__init__()
        self.backbone = MainBackbone(dim)
        self.classifier = ClassifierHead(dim, num_classes)
        self.expl_branches = nn.ModuleDict({name: ExplBranch(dim) for name in expl_type_names})

    def forward_main(self, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1, h2 = self.backbone(e_text)
        logits = self.classifier(h2)
        return logits, h1, h2

    def forward_branch(self, branch_name: str, e_expl: torch.Tensor) -> torch.Tensor:
        return self.expl_branches[branch_name](e_expl)


# =====================================================================
# Losses
# =====================================================================
def alignment_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if ALIGN_NORMALIZE:
        a = F.normalize(a, p=2, dim=-1)
        b = F.normalize(b, p=2, dim=-1)
    if ALIGN_LOSS == "cosine":
        return (1.0 - (a * b).sum(dim=-1)).mean()
    if ALIGN_LOSS == "mse":
        return F.mse_loss(a, b)
    raise ValueError(f"Unknown ALIGN_LOSS: {ALIGN_LOSS}")


# =====================================================================
# Predict / Eval
# =====================================================================
@torch.no_grad()
def predict_labels_text_only(
    model: nn.Module, e_text: np.ndarray, batch_size: int = 4096
) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, e_text.shape[0], batch_size):
        xb = torch.from_numpy(e_text[start: start + batch_size]).float().to(DEVICE)
        if isinstance(model, FullModel):
            logits, _, _ = model.forward_main(xb)
        else:
            logits = model(xb)
        preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def eval_text_only(
    model: nn.Module, e_text: np.ndarray, y: np.ndarray, name: str
) -> Tuple[float, float]:
    pred = predict_labels_text_only(model, e_text)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    log(f"  {name}: acc={acc:.4f} f1_macro={f1:.4f} (text-only)")
    return acc, f1


def _init_learning_history() -> Dict[str, List[float]]:
    return {"train_loss": [], "val_acc": [], "val_f1_macro": []}


def save_learning_curve(history: Dict[str, List[float]], out_path: str, title: str):
    setup_journal_plot_style()
    if not history.get("train_loss"):
        log("[WARN] No learning history to plot.")
        return

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)

    axes[0].plot(
        epochs,
        np.array(history["train_loss"], dtype=np.float64),
        marker=PLOT_MARKERS[0],
        color=PLOT_ACCENT_COLORS[0],
        linewidth=PLOT_LINEWIDTH,
        markersize=PLOT_MARKER_SIZE,
        label="Training loss",
    )
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, axis="y")
    axes[0].legend(frameon=False, loc="best")

    if history.get("val_acc"):
        axes[1].plot(
            epochs,
            np.array(history["val_acc"], dtype=np.float64),
            marker=PLOT_MARKERS[1],
            color=PLOT_ACCENT_COLORS[1],
            linewidth=PLOT_LINEWIDTH,
            markersize=PLOT_MARKER_SIZE,
            label="Validation accuracy",
        )
    if history.get("val_f1_macro"):
        axes[1].plot(
            epochs,
            np.array(history["val_f1_macro"], dtype=np.float64),
            marker=PLOT_MARKERS[2],
            color=PLOT_ACCENT_COLORS[4],
            linewidth=PLOT_LINEWIDTH,
            markersize=PLOT_MARKER_SIZE,
            label="Validation macro-F1",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, axis="y")
    axes[1].legend(frameon=False, loc="best")

    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=METRICS_DPI, bbox_inches="tight")
    _save_pdf_copy(fig, out_path)
    _save_svg_copy(fig, out_path)
    plt.close(fig)
    log(f"✅ Saved learning curve: {out_path}")


# =====================================================================
# Training loops
# =====================================================================
def _init_metric_history() -> Dict[str, List[float]]:
    return {"silhouette": [], "davies_bouldin": [], "calinski_harabasz": []}


def _maybe_eval_and_record_metrics(
    model: nn.Module,
    e_text_val: np.ndarray,
    y_val: np.ndarray,
    history: Dict[str, List[float]],
):
    if not METRICS_ENABLED:
        return
    reps = extract_classifier_representations(model, e_text_val)
    m = compute_cluster_metrics(reps, y_val)
    history["silhouette"].append(m["silhouette"])
    history["davies_bouldin"].append(m["davies_bouldin"])
    history["calinski_harabasz"].append(m["calinski_harabasz"])
    log(
        f"  metrics(val): silhouette={m['silhouette']:.4f} | "
        f"DB={m['davies_bouldin']:.4f} | CH={m['calinski_harabasz']:.4f}"
    )


def build_train_loader_for_epoch(
    dataset_obj: Dataset,
    train_texts: List[str],
    epoch: int,
) -> DataLoader:
    mode = str(TRAIN_ORDER_MODE).strip().lower()
    if mode == "none":
        return DataLoader(dataset_obj, batch_size=BATCH_SIZE, shuffle=True)
    order = build_train_order_indices(train_texts, mode=mode, epoch=epoch)
    sampler = FixedOrderSampler(order)
    return DataLoader(dataset_obj, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False)


def train_epoch_baseline(
    model: nn.Module, loader: DataLoader, optim_: torch.optim.Optimizer
) -> float:
    model.train()
    total = 0.0
    for step, batch in enumerate(loader, start=1):
        e_text = batch["e_text"].to(DEVICE)
        y = batch["y"].to(DEVICE)

        logits = model(e_text)
        loss = F.cross_entropy(logits, y)
        optim_.zero_grad()
        loss.backward()
        optim_.step()
        total += float(loss.item())

        if step % 20 == 0 or step == len(loader):
            log(f"  train step {step}/{len(loader)} loss={loss.item():.4f}")
    return total / max(1, len(loader))


def train_epoch_full(
    model: FullModel,
    loader: DataLoader,
    optim_: torch.optim.Optimizer,
    expl_cfgs: List[Dict[str, Any]],
) -> float:
    model.train()
    total = 0.0
    for step, batch in enumerate(loader, start=1):
        e_text = batch["e_text"].to(DEVICE)
        y = batch["y"].to(DEVICE)

        logits, h1, h2 = model.forward_main(e_text)
        loss_ce = F.cross_entropy(logits, y)
        pred = torch.argmax(logits, dim=1)
        mis_mask = pred != y

        target = h1 if ALIGN_TARGET == "h1" else h2
        loss_align = 0.0
        for cfg in expl_cfgs:
            name = cfg["name"]
            w = float(cfg.get("weight", 0.0))
            apply_mode = str(cfg.get("apply", "all"))
            if w <= 0:
                continue
            e_expl = batch[name].to(DEVICE)
            v = model.forward_branch(name, e_expl)

            if apply_mode == "all":
                loss_align = loss_align + w * alignment_loss(target, v)
            elif apply_mode == "misclassified":
                if mis_mask.any():
                    loss_align = loss_align + w * alignment_loss(target[mis_mask], v[mis_mask])
            elif apply_mode == "correct":
                cor_mask = ~mis_mask
                if cor_mask.any():
                    loss_align = loss_align + w * alignment_loss(target[cor_mask], v[cor_mask])
            else:
                raise ValueError(f"Unknown apply mode: {apply_mode}")

        loss = loss_ce + loss_align
        optim_.zero_grad()
        loss.backward()
        optim_.step()
        total += float(loss.item())

        if step % 20 == 0 or step == len(loader):
            log(
                f"  train step {step}/{len(loader)} loss={loss.item():.4f} | "
                f"ce={loss_ce.item():.4f} | align={float(loss_align):.4f}"
            )
    return total / max(1, len(loader))


def fit_with_val_selection_baseline(
    model: nn.Module,
    e_text_train: np.ndarray,
    y_train: np.ndarray,
    train_texts: List[str],
    e_text_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
) -> Tuple[nn.Module, Dict[str, List[float]], Dict[str, List[float]]]:
    ds = SimpleTextDataset(e_text_train, y_train)
    optim_ = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val_acc = -1.0
    best_state = None
    metric_history = _init_metric_history()
    learning_history = _init_learning_history()

    for epoch in range(1, epochs + 1):
        log(f"\n===== Epoch {epoch}/{epochs} (baseline) | order={TRAIN_ORDER_MODE} =====")
        loader = build_train_loader_for_epoch(ds, train_texts=train_texts, epoch=epoch)
        t0 = time.perf_counter()
        loss = train_epoch_baseline(model, loader, optim_)
        log(f"Epoch {epoch} time={time.perf_counter()-t0:.2f}s | train_loss={loss:.4f}")

        acc, f1 = eval_text_only(model, e_text_val, y_val, "val")
        learning_history["train_loss"].append(float(loss))
        learning_history["val_acc"].append(float(acc))
        learning_history["val_f1_macro"].append(float(f1))
        _maybe_eval_and_record_metrics(model, e_text_val, y_val, metric_history)

        if acc > best_val_acc:
            best_val_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            log(f"  [BEST] new best val acc={best_val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"Loaded best model (val acc={best_val_acc:.4f})")
    return model, metric_history, learning_history


def refresh_feedback_embeddings(
    model: FullModel,
    clients: OllamaClients,
    texts: List[str],
    y_true: np.ndarray,
    current_pred: np.ndarray,
    label_title_map: Dict[int, str],
    base_dim: int,
    e_expl_feedback_current: np.ndarray,
) -> np.ndarray:
    mis_mask = current_pred != y_true
    if not mis_mask.any():
        return e_expl_feedback_current

    mis_indices = np.where(mis_mask)[0]
    log(f"  🔄 Refreshing feedback for {len(mis_indices)} misclassified samples.")
    prompts = [
        prompt_error_feedback(texts[i], int(current_pred[i]), int(y_true[i]), label_title_map)
        for i in mis_indices
    ]
    new_expl_texts = generate_texts_parallel(clients, prompts)
    new_embs = embed_texts(clients, new_expl_texts)
    new_embs = align_dim(new_embs, base_dim)

    updated = e_expl_feedback_current.copy()
    for idx_in_batch, orig_idx in enumerate(mis_indices):
        updated[orig_idx] = new_embs[idx_in_batch]
    return updated


def fit_with_val_selection_full(
    model: FullModel,
    e_text_train: np.ndarray,
    y_train: np.ndarray,
    train_texts: List[str],
    e_expl_train_map: Dict[str, Optional[np.ndarray]],
    e_text_val: np.ndarray,
    y_val: np.ndarray,
    expl_cfgs: List[Dict[str, Any]],
    epochs: int,
    clients: Optional[OllamaClients] = None,
    label_title_map: Optional[Dict[int, str]] = None,
    base_dim: Optional[int] = None,
) -> Tuple[FullModel, Dict[str, List[float]], Dict[str, List[float]]]:
    expl_names = [c["name"] for c in expl_cfgs]
    ds = MultiBranchDataset(e_text_train, y_train, e_expl_train_map, expl_names)
    optim_ = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val_acc = -1.0
    best_state = None
    metric_history = _init_metric_history()
    learning_history = _init_learning_history()

    feedback_branch_name = "type3_error_feedback"
    adaptive_enabled = ADAPTIVE_FEEDBACK and (feedback_branch_name in e_expl_train_map)
    if adaptive_enabled:
        if clients is None or label_title_map is None or base_dim is None:
            raise ValueError("Adaptive feedback requires clients, label_title_map, and base_dim.")
        log("Adaptive feedback ENABLED: type3_error_feedback will be refreshed periodically.")

    for epoch in range(1, epochs + 1):
        if adaptive_enabled and (epoch % ADAPTIVE_FEEDBACK_EVERY_N_EPOCHS == 0):
            current_pred = predict_labels_text_only(model, e_text_train)
            new_feedback_arr = refresh_feedback_embeddings(
                model,
                clients,
                train_texts,
                y_train,
                current_pred,
                label_title_map,
                base_dim,
                e_expl_train_map[feedback_branch_name],
            )
            e_expl_train_map[feedback_branch_name] = new_feedback_arr
            ds.update_branch(feedback_branch_name, new_feedback_arr)

        log(f"\n===== Epoch {epoch}/{epochs} (full) | order={TRAIN_ORDER_MODE} =====")
        loader = build_train_loader_for_epoch(ds, train_texts=train_texts, epoch=epoch)
        t0 = time.perf_counter()
        loss = train_epoch_full(model, loader, optim_, expl_cfgs)
        log(f"Epoch {epoch} time={time.perf_counter()-t0:.2f}s | train_loss={loss:.4f}")

        acc, f1 = eval_text_only(model, e_text_val, y_val, "val")
        learning_history["train_loss"].append(float(loss))
        learning_history["val_acc"].append(float(acc))
        learning_history["val_f1_macro"].append(float(f1))
        _maybe_eval_and_record_metrics(model, e_text_val, y_val, metric_history)

        if acc > best_val_acc:
            best_val_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            log(f"  [BEST] new best val acc={best_val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"Loaded best model (val acc={best_val_acc:.4f})")
    return model, metric_history, learning_history


# =====================================================================
# Explanation precompute (full only)
# =====================================================================
def build_expl_embeddings_for_types(
    clients: OllamaClients,
    type_names: List[str],
    texts: List[str],
    y: np.ndarray,
    label_title_map: Dict[int, str],
    base_dim: int,
    pred_labels_for_feedback: Optional[np.ndarray] = None,
    llm_sample_indices: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for tn in type_names:
        log(f"\n▶ Building explanation embeddings for {tn}")
        prompts = build_prompts_for_type(
            tn,
            texts=texts,
            y=y,
            label_title_map=label_title_map,
            pred_labels=pred_labels_for_feedback,
        )
        expl_texts = generate_texts_parallel(clients, prompts)
        invalid_count = sum(1 for x in expl_texts if not _is_valid_generation_text(x))
        if invalid_count > 0:
            raise RuntimeError(
                f"{tn}: {invalid_count}/{len(expl_texts)} invalid explanation texts remained after generation."
            )

        if LLM_SAMPLE_ENABLED and llm_sample_indices is not None:
            save_and_print_llm_output_samples(
                type_name=tn,
                texts=texts,
                y=y,
                prompts=prompts,
                outputs=expl_texts,
                label_title_map=label_title_map,
                sample_indices=llm_sample_indices,
                pred_labels=pred_labels_for_feedback if tn == "type3_error_feedback" else None,
            )

        e_expl = embed_texts(clients, expl_texts)
        e_expl = align_dim(e_expl, base_dim)
        out[tn] = e_expl.astype(np.float32)
    return out


# =====================================================================
# Main
# =====================================================================
def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision('high')
        except AttributeError:
            pass

    log(f"Dataset: {DATASET_NAME}")
    log(f"RUN_MODE: {RUN_MODE}")
    log(f"TRAIN_ORDER_MODE: {TRAIN_ORDER_MODE}")
    log(f"GEN_THINKING_ENABLED: {GEN_THINKING_ENABLED} | OUTPUT_MODE: {GEN_OUTPUT_WHEN_THINKING}")
    log(f"GEN_MAX_TOKENS_EFFECTIVE: {_effective_gen_max_tokens()} | no_think={GEN_MAX_TOKENS_NO_THINK} | think={GEN_MAX_TOKENS_THINK}")
    log(f"TEMP: {GEN_TEMPERATURE} | TOP_P: {GEN_TOP_P} | GEN_USE_CHAT_ENDPOINT: {GEN_USE_CHAT_ENDPOINT}")
    log(f"ADAPTIVE_FEEDBACK: {ADAPTIVE_FEEDBACK} (refresh every {ADAPTIVE_FEEDBACK_EVERY_N_EPOCHS} epoch(s))")

    setup_journal_plot_style()
    log(f"TSNE_ENABLED: {TSNE_ENABLED} | METRICS_ENABLED: {METRICS_ENABLED}")
    log(f"LLM_SAMPLE_ENABLED: {LLM_SAMPLE_ENABLED} | LLM_SAMPLE_N: {min(LLM_SAMPLE_N, 9)} | CSV={LLM_SAMPLE_SAVE_CSV}")
    log(f"PLOT_SAVE_PDF={PLOT_SAVE_PDF} | PLOT_SAVE_SVG={PLOT_SAVE_SVG} | theme_background={PLOT_BACKGROUND}")

    raw_ds = build_dataset(DATASET_NAME, text2text_model_usage=False, use_prompts=True, seed=SEED)
    dataset = normalize_dataset(raw_ds, DATASET_NAME)
    for split in dataset:
        log(f"  split={split} size={len(dataset[split]['text'])}")

    num_classes = NUM_CLASSES.get(DATASET_NAME)
    if num_classes is None:
        all_labels = []
        for k in dataset:
            all_labels.extend(dataset[k]["label"])
        num_classes = int(max(all_labels)) + 1
    log(f"Num classes: {num_classes}")

    label_title_map = build_label_title_map(DATASET_NAME, num_classes, raw_dataset=raw_ds)

    if "validation" not in dataset:
        log("[INFO] No validation split found. Creating a small validation split from train (10%).")
        texts = dataset["train"]["text"]
        labels = np.array(dataset["train"]["label"], dtype=np.int64)
        idx = np.arange(len(labels))
        np.random.shuffle(idx)
        cut = max(1, int(0.1 * len(idx)))
        val_idx, tr_idx = idx[:cut], idx[cut:]
        dataset["validation"] = {
            "text": [texts[i] for i in val_idx],
            "label": [int(labels[i]) for i in val_idx],
        }
        dataset["train"] = {
            "text": [texts[i] for i in tr_idx],
            "label": [int(labels[i]) for i in tr_idx],
        }

    clients = OllamaClients()

    train_texts = dataset["train"]["text"]
    y_train = np.array(dataset["train"]["label"], dtype=np.int64)
    val_texts = dataset["validation"]["text"]
    y_val = np.array(dataset["validation"]["label"], dtype=np.int64)

    log("\n▶ Embedding TRAIN text")
    e_text_train = embed_texts(clients, train_texts)
    base_dim = int(e_text_train.shape[1])
    log(f"Embedding dim (base_dim): {base_dim}")

    log("\n▶ Embedding VAL text")
    e_text_val = embed_texts(clients, val_texts)
    e_text_val = align_dim(e_text_val, base_dim)

    # --------------------------
    # Baseline mode
    # --------------------------
    if RUN_MODE == "baseline_softmax":
        log("\n===== BASELINE MODE =====")
        if BASELINE_ARCH == "linear":
            model = SoftmaxBaselineLinear(dim=base_dim, num_classes=num_classes).to(DEVICE)
        elif BASELINE_ARCH == "mlp":
            model = SoftmaxBaselineMLP(dim=base_dim, num_classes=num_classes).to(DEVICE)
        else:
            raise ValueError(f"Unknown BASELINE_ARCH: {BASELINE_ARCH}")

        log(f"Baseline arch: {BASELINE_ARCH}")
        log(f"Baseline trainable params: {count_trainable_params(model):,}")

        model, metric_history, learning_history = fit_with_val_selection_baseline(
            model=model,
            e_text_train=e_text_train,
            y_train=y_train,
            train_texts=train_texts,
            e_text_val=e_text_val,
            y_val=y_val,
            epochs=EPOCHS_BASELINE,
        )

        log("\n===== FINAL EVALUATION (baseline) =====")
        eval_text_only(model, e_text_val, y_val, "val_final")

        if METRICS_ENABLED:
            outp = os.path.join(METRICS_SAVE_DIR, "metrics_baseline_val.png")
            save_metrics_curve(metric_history, outp, title="Clustering metrics over epochs (validation)")
            save_learning_curve(
                learning_history,
                os.path.join(METRICS_SAVE_DIR, "learning_baseline_val.png"),
                title="Training dynamics (validation)",
            )

        maybe_save_tsne_for_split(
            model, e_text_val, y_val, split_name="val",
            num_classes=num_classes, label_title_map=label_title_map,
        )

        if "test" in dataset:
            test_texts = dataset["test"]["text"]
            y_test = np.array(dataset["test"]["label"], dtype=np.int64)
            log("\n▶ Embedding TEST text")
            e_text_test = embed_texts(clients, test_texts)
            e_text_test = align_dim(e_text_test, base_dim)
            eval_text_only(model, e_text_test, y_test, "test")
            maybe_save_tsne_for_split(
                model, e_text_test, y_test, split_name="test",
                num_classes=num_classes, label_title_map=label_title_map,
            )
        else:
            log("[INFO] No test split available.")

        log("\nDone.")
        return

    # --------------------------
    # Full mode
    # --------------------------
    if RUN_MODE != "full":
        raise ValueError(f"Unknown RUN_MODE: {RUN_MODE}")

    expl_type_names = [c["name"] for c in EXPL_TYPES]
    log(f"Expl types: {expl_type_names}")
    log(f"ALIGN_TARGET={ALIGN_TARGET} | ALIGN_LOSS={ALIGN_LOSS} | normalize={ALIGN_NORMALIZE}")
    log(f"USE_WARMUP={USE_WARMUP} | warmup_epochs={EPOCHS_WARMUP} | main_epochs={EPOCHS_MAIN}")

    model_full = FullModel(dim=base_dim, num_classes=num_classes, expl_type_names=expl_type_names).to(DEVICE)
    log(f"Full model trainable params: {count_trainable_params(model_full):,}")

    if USE_WARMUP and EPOCHS_WARMUP > 0:
        log("\n===== WARMUP (text-only CE) =====")
        zero_map = {name: None for name in expl_type_names}
        model_full, warm_hist, warm_learning_hist = fit_with_val_selection_full(
            model=model_full,
            e_text_train=e_text_train,
            y_train=y_train,
            train_texts=train_texts,
            e_expl_train_map=zero_map,
            e_text_val=e_text_val,
            y_val=y_val,
            expl_cfgs=[{"name": n, "weight": 0.0, "apply": "all"} for n in expl_type_names],
            epochs=EPOCHS_WARMUP,
            clients=None,
            label_title_map=None,
            base_dim=None,
        )
        if METRICS_ENABLED:
            outp = os.path.join(METRICS_SAVE_DIR, "metrics_full_warmup_val.png")
            save_metrics_curve(warm_hist, outp, title="Clustering metrics over epochs (validation)")
            save_learning_curve(
                warm_learning_hist,
                os.path.join(METRICS_SAVE_DIR, "learning_full_warmup_val.png"),
                title="Warm-up training dynamics (validation)",
            )

    log("\n===== PRECOMPUTE EXPLANATIONS (train-only) =====")
    llm_sample_indices = (
        build_llm_sample_indices(
            n_items=len(train_texts),
            n_samples=LLM_SAMPLE_N,
            seed=LLM_SAMPLE_RANDOM_STATE,
        )
        if LLM_SAMPLE_ENABLED
        else None
    )
    if llm_sample_indices is not None:
        log(f"LLM sample indices ({len(llm_sample_indices)}): {llm_sample_indices.tolist()}")

    pred_for_feedback = None
    if any(t["name"] == "type3_error_feedback" for t in EXPL_TYPES):
        log("▶ Predicting labels for error_feedback prompts (text-only)")
        pred_for_feedback = predict_labels_text_only(model_full, e_text_train)

    e_expl_train_map = build_expl_embeddings_for_types(
        clients=clients,
        type_names=expl_type_names,
        texts=train_texts,
        y=y_train,
        label_title_map=label_title_map,
        base_dim=base_dim,
        pred_labels_for_feedback=pred_for_feedback,
        llm_sample_indices=llm_sample_indices,
    )

    log("\n===== MAIN TRAINING (CE + alignment) =====")
    model_full, main_hist, main_learning_hist = fit_with_val_selection_full(
        model=model_full,
        e_text_train=e_text_train,
        y_train=y_train,
        train_texts=train_texts,
        e_expl_train_map=e_expl_train_map,
        e_text_val=e_text_val,
        y_val=y_val,
        expl_cfgs=EXPL_TYPES,
        epochs=EPOCHS_MAIN,
        clients=clients,
        label_title_map=label_title_map,
        base_dim=base_dim,
    )

    log("\n===== FINAL EVALUATION (text-only inference) =====")
    eval_text_only(model_full, e_text_val, y_val, "val_final")

    if METRICS_ENABLED:
        outp = os.path.join(METRICS_SAVE_DIR, "metrics_full_main_val.png")
        save_metrics_curve(main_hist, outp, title="Clustering metrics over epochs (validation)")
        save_learning_curve(
            main_learning_hist,
            os.path.join(METRICS_SAVE_DIR, "learning_full_main_val.png"),
            title="Training dynamics (validation)",
        )

    maybe_save_tsne_for_split(
        model_full, e_text_val, y_val, split_name="val",
        num_classes=num_classes, label_title_map=label_title_map,
    )

    if "test" in dataset:
        test_texts = dataset["test"]["text"]
        y_test = np.array(dataset["test"]["label"], dtype=np.int64)
        log("\n▶ Embedding TEST text")
        e_text_test = embed_texts(clients, test_texts)
        e_text_test = align_dim(e_text_test, base_dim)
        eval_text_only(model_full, e_text_test, y_test, "test")
        maybe_save_tsne_for_split(
            model_full, e_text_test, y_test, split_name="test",
            num_classes=num_classes, label_title_map=label_title_map,
        )
    else:
        log("[INFO] No test split available.")

    log("\nDone.")


if __name__ == "__main__":
    main()