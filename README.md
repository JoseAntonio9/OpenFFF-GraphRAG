# OpenFFF-GraphRAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**OpenFFF-GraphRAG** is an open-source framework combining deterministic **STL geometry analysis**, a **DfAM Knowledge Graph**, **Physics-Informed Machine Learning (PIML + SHAP)**, and **Tool-Augmented LLMs** for Fused Filament Fabrication (FFF/FDM) design verification and parameter optimization.

> **Working Paper:** See [`docs/`](docs/) for the full mathematical formulation, ontology design, and `FFF-Bench` evaluation protocol.

## Architecture
1. **Geometry Analyzer (`trimesh`):** Evaluates candidate build orientations, critical overhang area (>45 deg), and nozzle bead-width discretization residuals.
2. **DfAM Knowledge Graph (`NetworkX`):** Formalizes polymers ($T_g$, print windows), process parameters, defects, and design rules.
3. **Physics-Informed Surrogate (`PIML + SHAP`):** Augments experimental datasets with physical descriptors (volumetric flow rate $Q$, bead aspect ratio $w/h$, thermal index $\Pi_T$, and orthotropic raster decomposition) with Shapley explanations.
4. **LLM Orchestrator & `FFF-Bench`:** Grounds recommendations in deterministic tool calls and benchmarks *Zero-Shot* vs. *Text-RAG* vs. *OpenFFF-GraphRAG*.

## Quickstart

```bash
git clone https://github.com/[JoseAntonio9]/OpenFFF-GraphRAG.git
cd OpenFFF-GraphRAG
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
pytest
```

## License
Released under the [MIT License](LICENSE).
