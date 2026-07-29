# Embedding the Reason: Rationale-Driven Error-Aware Knowledge Distillation for Lightweight Text Classification

Official implementation of the paper **"Embedding the Reason"** [To be Updated]

## 📖 Overview

This repository provides a novel framework for transferring the deep semantic reasoning capabilities of Large Language Models (LLMs) into lightweight text classifiers through **rationale-driven, error-aware knowledge distillation**. 

Unlike conventional knowledge distillation methods that merely mimic output probabilities or intermediate features, our approach leverages three distinct types of LLM-generated explanations:
1. **Input Descriptions**: General semantic anchoring for all samples.
2. **Gold-Standard Rationales**: Discriminative knowledge transfer from correct class reasoning.
3. **Error-Driven Corrective Feedback**: Targeted supervision on misclassified samples.

The framework employs a transient geometric alignment mechanism that reshapes the student's latent representation space to align with these rationales. Crucially, this alignment is selectively masked to focus exclusively on misclassified samples, preventing the propagation of teacher hallucinations and forcing the student to learn directly from its own weaknesses.

## ✨ Key Features

- **Low-Cost Inference**: All auxiliary explanation branches are discarded after training, resulting in negligible additional computational overhead.
- **Misclassification-Aware Masking**: Focuses supervision exactly where the student struggles most.
- **Adaptive Feedback Refresh**: Error-driven feedback evolves dynamically in tandem with the student's learning progress.
- **Comprehensive Evaluation**: Includes t-SNE visualizations and quantitative clustering metrics (Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index).
- **Flexible Teacher Selection**: Supports both homogeneous (single LLM) and heterogeneous (multiple LLMs) teacher configurations.
- **Sustainable AI Practices**: Offline distillation with persistent JSONL caching to minimize energy consumption and decouple LLM inference from iterative optimization.

## 📁 Repository Structure

```text
.
├── local_training_ollama_w_ablations.py   # Main training and evaluation script
├── dataset_builder.py                      # Modular dataset loading utilities
├── label_titles.py                         # Centralized label-to-title mappings
├── dataset_label_info.py                   # Class label definitions and converters
├── data/                                   # (User-provided) Local dataset files
├── img/                                    # (Generated) Visualization outputs
│   ├── ablation_plots/                     # Bar charts and heatmaps
│   ├── tsne_plots/                         # t-SNE visualizations
│   └── cluster_metrics/                    # Clustering metric evolution plots
├── cache_ollama_main/                      # (Generated) Persistent LLM cache
├── llm_output_samples/                     # (Generated) Sample LLM outputs for inspection
└── README.md                               # This file