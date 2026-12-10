<div align="center">

<h1>BriE-RAG</h1>
<p><strong>Beyond Relevance<br>Bridge-Guided Evidence-Set Completion for Multi-Hop GraphRAG</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <img src="https://img.shields.io/badge/Demo-CPU%20%7C%20Offline-2da44e" alt="CPU offline demo" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training-and-apis">Training & APIs</a> ·
  <a href="#license">License</a>
</p>

</div>

## Overview

BriE-RAG builds a relation-free entity–document graph, follows bridge entities to recover complementary evidence, and ranks the reached documents for multi-hop question answering.

<p align="center">
  <img src="assets/method.png" alt="BriE-RAG method overview from the paper" width="100%" />
  <br><sub>Graph construction, bridge-guided evidence-set completion, and evidence ranking.</sub>
</p>

**Build the graph** → **Follow bridge entities** → **Complete the evidence set**

<details>
<summary>View the motivation figure from the paper</summary>

<p align="center">
  <img src="assets/motivation.png" alt="BriE-RAG motivation from the paper" width="85%" />
</p>

</details>

## Quick start

Python 3.10+ is required. The bundled demo runs on CPU with no API key or model download.

```bash
git clone https://github.com/ManzongH/BriE-RAG.git
cd BriE-RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

python -m brie_rag.cli demo --config configs/demo.json
```

The command prints retrieved paths, bridge entities, and ranked document IDs. It uses six synthetic documents, hashing embeddings, and heuristic action scores.

For learned policy retrieval, download the pre-trained checkpoint: **[Download model checkpoint from Google Drive](https://drive.google.com/file/d/1uZoPM1IN0pCjPbztwQAfaaXHZ8CkhP8P/view?usp=drive_link)** and configure `policy_model_path` and `policy_embedding_path` in [configs/policy.example.json](configs/policy.example.json).

## Build and evaluate

```bash
python -m brie_rag.cli build \
  --config configs/demo.json \
  --corpus examples/corpus.jsonl \
  --output artifacts/training/demo/graph.pkl

python -m brie_rag.cli evaluate \
  --config configs/demo.json \
  --graph artifacts/training/demo/graph.pkl \
  --questions examples/questions.jsonl \
  --output artifacts/output/demo-metrics.json \
  --top-k 5
```

Results include `Recall@K` (support coverage), `FR@K` (complete support recovery), and `MGR@K` (recovery of support missing from the seeds). Generated files stay under `artifacts/`.

For your own data, replace the example paths. Corpus records use `id`, `title`, and `context`; question records use `id`, `question`, and `supporting_doc_ids`, whose IDs must match the corpus.

## Training and APIs

<details>
<summary>Expand configuration</summary>

```bash
pip install -e ".[policy,llm]"
```

Training scripts are in `scripts/train/` and `scripts/data/`. Configure service endpoints in your config file or via environment variables:

| Service | Environment variables |
| --- | --- |
| Chat | `BRIE_RAG_LLM_API_KEY`, `BRIE_RAG_LLM_BASE_URL`, `BRIE_RAG_LLM_MODEL` |
| Embeddings | `BRIE_RAG_EMBEDDING_API_KEY`, `BRIE_RAG_EMBEDDING_BASE_URL`, `BRIE_RAG_EMBEDDING_MODEL` |

See [configs/policy.example.json](configs/policy.example.json) and `python -m brie_rag.cli --help` for details.

</details>

## License

[MIT](LICENSE). Figures are rendered from the paper's original method and motivation diagrams.

## About

This work is developed by the Data Mining and Computing Lab (DMiC Lab) at Hefei University of Technology. For more research on knowledge graphs, retrieval-augmented generation, and data mining, visit our [GitHub organization](https://github.com/DMiC-Lab-HFUT) or explore other projects at [lab.zhonghuapu.com](https://lab.zhonghuapu.com/).
