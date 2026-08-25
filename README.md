# CAR-VQA: Cognitive-Aware Commonsense Retrieval for Visual Question Answering

This repository implements the **Cognitive-Aware Retriever (CAR)**, a
training-free, multistage commonsense retrieval method for knowledge-augmented
Visual Question Answering (VQA). Given an image and a question, CAR retrieves
structured commonsense knowledge from ATOMIC2020 organized into three cognitive
layers, then feeds it to a Vision-Language Model (VLM) to produce the answer.

## Pipeline Overview

1. **Encoding** — CLIP encodes the image, the question, and a BLIP-2 caption
   into three independent query streams.
2. **Cognitive-Aware Retrieval** — for each stream, a three-stage retrieval
   chain (Perceptual -> Dynamics -> Inference) runs over a global FAISS index of
   ATOMIC2020, with spreading-activation re-ranking and alpha-tuning query
   interpolation.
3. **Prompt Building** — retrieved facts from the three streams are merged per
   cognitive layer and formatted into a structured VLM prompt.
4. **VLM Answering** — a VLM (e.g. Qwen2-VL) reads the image and prompt and
   produces the final answer.

## Repository Structure

```
src/
├── config.py                 # Configuration dataclasses + YAML loader
├── configs/
│   └── default.yaml          # Default configuration
├── encoders/
│   └── embeddings.py         # CLIPEncoder, BLIP2Captioner, EncoderManager
├── retrieval/
│   ├── faiss_index.py        # FAISSIndex + cognitive-stage mapping
│   └── retriever.py          # CommonsenseRetriever (3-stage cognitive retrieval)
├── dataset/
│   ├── adapters.py           # Dataset adapters (ScienceQA, MMMU, A-OKVQA, OK-VQA, TextVQA)
│   └── sample_builder.py     # SampleBuilder (encode + retrieve per sample)
├── evaluation/
│   └── vqa_evaluator.py      # OpenEndedEvaluator + official VQA accuracy metric
├── scripts/
│   ├── build_atomic_index.py # Build the ATOMIC2020 CLIP FAISS index
│   └── build_vlm_prompts.py  # Preprocess + build VLM prompts
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.9+
- A CUDA-capable GPU is recommended (CPU works but is slow).
- The [ATOMIC2020](https://allenai.org/data/atomic-2020) dataset
  (`atomic2020_data-feb2021`) with `train.tsv`, `dev.tsv`, `test.tsv`.

## Installation

```bash
pip install -r requirements.txt
```

## Step 1 — Build the ATOMIC2020 Index

Download and extract ATOMIC2020, then build the CLIP FAISS index and its
metadata:

```bash
python scripts/build_atomic_index.py \
    --data-dir path/to/atomic2020_data-feb2021 \
    --output-dir data \
    --clip-model openai/clip-vit-large-patch14 \
    --batch-size 32
```

This writes `data/atomic_clip.index` and `data/id2text.csv`. Point the
`retrieval.index_path` and `retrieval.metadata_path` fields in
`configs/default.yaml` at these files.

## Step 2 — Build VLM Prompts

Run the retrieval pipeline and format prompts. You can process a dataset
directly from HuggingFace:

```bash
python scripts/build_vlm_prompts.py \
    --config configs/default.yaml \
    --dataset derek-thomas/ScienceQA \
    --dataset-name scienceqa \
    --split test \
    --output outputs/vlm_prompts.pt
```

Supported `--dataset-name` values: `scienceqa`, `mmmu`, `aokvqa`, `okvqa`,
`textvqa`. For large datasets on limited RAM, preprocess into shards and pass
multiple `--data` files with `--output-shards N`.

## Step 3 — Run the VLM and Evaluate

Load the generated prompts, run your VLM of choice on `prompt_text` + `image` and collect predictions. 
   
   - For multiple-choice datasets, accuracy is a simple match against `label`. 
   
   - For open-ended datasets (TextVQA, OK-VQA, VQAv2), use the official VQA accuracy metric:

```python
from evaluation import OpenEndedEvaluator

evaluator = OpenEndedEvaluator()
results = evaluator.evaluate(inference_results)   # each item: id, raw_response, answers
evaluator.save_results(results, "outputs/results.json", dataset="TextVQA")
print(results["overall_accuracy"])
```

## Configuration

| Section     | Key                    | Meaning                                             |
|-------------|------------------------|-----------------------------------------------------|
| `encoder`   | `clip_model_id`        | CLIP model for embeddings                           |
|             | `blip2_model_id`       | BLIP-2 model for captioning                         |
|             | `device`, `use_fp16`   | Compute device and half precision                   |
| `retrieval` | `index_path`           | FAISS index path                                    |
|             | `metadata_path`        | id-to-text metadata path                            |
|             | `k_retrieve_per_stage` | FAISS candidates fetched per stage                  |
|             | `k_final_per_stage`    | facts kept per cognitive stage                      |
|             | `tau`                  | similarity threshold                                |
|             | `chain_boost`          | spreading-activation boost factor                   |
|             | `alpha`                | query interpolation weight (original vs context)    |
| `vlm`       | `model_id`, ...        | answer VLM settings                                 |

Override any value from the CLI, e.g. `--override retrieval.alpha=0.7`.

## Python API

```python
from encoders import EncoderManager
from retrieval import FAISSIndex, CommonsenseRetriever
from dataset import SampleBuilder

encoder = EncoderManager(device="cuda")
faiss_index = FAISSIndex("data/atomic_clip.index", "data/id2text.csv")
retriever = CommonsenseRetriever(faiss_index)
builder = SampleBuilder(encoder, retriever)

sample = {"question": "What is this?", "choices": ["A", "B", "C"], "image": pil_image}
processed = builder.build_sample(sample)
```
