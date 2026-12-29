# Entropy Equilibrium Sampling: Tuning-Free Truncation for Language Model Decoding

**EMNLP 2026 · Main Conference**

[Paper (OpenReview)](https://openreview.net/forum?id=YjnRdRvMG6) · [Repository](https://github.com/shuanncai/Entropy-Equilibrium-Sampling) · [Errata](ERRATA.md)

Entropy Equilibrium Sampling (**EES**) is a distribution-adaptive decoding method that selects a candidate set at each generation step by comparing **normalized entropy** with **cumulative probability mass**. It requires no truncation-specific hyperparameter tuning or auxiliary model. Generation temperature remains a user-controlled setting.

> **Code release status:** This public repository currently contains an earlier implementation. The code used for the camera-ready experiments has not yet been synchronized here. The method description and results below reflect the camera-ready paper.

## Overview

Sampling methods balance reliable, high-probability continuations with diverse alternatives. Their truncation settings can depend on the model, task, and temperature. EES instead determines how many tokens to retain from the current predictive distribution using the same sequential rule across settings.

- **Adaptive candidate sets:** The retained prefix can change at every decoding step.
- **Tuning-free truncation:** EES does not require selecting a top-k, top-p, or task-specific truncation threshold.
- **No auxiliary model:** The decision uses the language model's own next-token probabilities.
- **Broad evaluation:** The paper studies question answering, mathematical reasoning, and open-ended generation.

## Method

At each decoding step, let the temperature-adjusted token probabilities be sorted as $p_1 \ge p_2 \ge \cdots \ge p_n$, where $n$ is the vocabulary size. For each ranked prefix of size $k \ge 2$, define:

$$
P_k = \sum_{i=1}^{k} p_i,
\qquad
\bar H_k = -\frac{1}{\log k}\sum_{i=1}^{k}\frac{p_i}{P_k}\log\frac{p_i}{P_k}.
$$

$P_k$ measures the probability **coverage** of the prefix. $\bar H_k$ measures **relative uncertainty** within its renormalized distribution. Both quantities lie in $[0,1]$.

EES uses a **first-crossing rule**:

$$
\kappa = \min\left(\{k\in\{2,\ldots,n\}:\bar H_k<P_k\}\cup\{n+1\}\right),
\qquad
k^* = \min\{\kappa-1,n\}.
$$

1. Scan the ranked prefixes in increasing order, starting at $k=2$.
2. Stop at the first index $\kappa$ satisfying $\bar H_\kappa<P_\kappa$.
3. Retain the preceding top-$(\kappa-1)$ prefix. If no violation occurs, retain all $n$ tokens.
4. Renormalize the retained probabilities and sample the next token.

In particular, a first violation at $k=2$ retains one token. The generalized rule in the paper uses a scaling factor $\theta$; the main EES method fixes $\theta=1$ across tasks and temperatures.

## Results reported in the paper

The main QA evaluation compares EES with eight stochastic sampling baselines and two deterministic decoding methods on CommonsenseQA and StrategyQA. Baseline truncation hyperparameters are selected on validation data for each temperature, while EES uses its fixed rule.

The table below summarizes EES accuracy, averaged across $\tau\in\{0.5,0.8,1.0\}$. Each per-temperature score in the paper is averaged over five runs.

| Model | CommonsenseQA | StrategyQA |
| --- | ---: | ---: |
| Qwen2.5-7B | 84.00% | 76.28% |
| Llama3.1-8B | 77.02% | 74.75% |
| Qwen2.5-32B | 89.03% | 80.37% |

On GSM8K with Qwen3-8B, EES achieves **62.53%** average accuracy without thinking and **66.72%** with thinking. In thinking mode, accuracy ranges from **66.64% to 66.76%** across the evaluated temperatures without retuning a truncation hyperparameter.

See the paper for the full baseline comparisons, accuracy-diversity analysis, creative-writing evaluations, and experimental settings.

## Errata and clarifications

The following corrections and dataset-split clarifications apply to the published paper (see [ERRATA.md](ERRATA.md) for full details):

| Location | Original paper | Correction / clarification |
| --- | --- | --- |
| Table 10 (Appendix J): Eta (`Fixed@τ=0.8` at `τ=0.5`) | `71.84` (`η=6e-4`) | **`77.17`** (`η=6e-4`) |
| Table 10 (Appendix J): Eta transfer drop `Δ` at `τ=0.5` | `−5.32` | **`—` (`0.00` pp)** |
| Section 4.2 & Appendix J text | Baseline drop of 4.6–7.2% across temperatures | Scoped to **settings where the optimal hyperparameter changes** across temperatures (`0.00` pp when optimal hyperparameters coincide) |
| Table 7 (Appendix E): StrategyQA test size | `2,290` Train / `490` Test | Evaluation uses a **custom labeled split** from the public StrategyQA training set: **`1,599` Train / `319` Validation / `687` Test** (`data/strategy_qa/`) |

All EES results and all other tables in the paper (Tables 1–6, 8–9, and 11–13) are unaffected.

## Repository structure

```text
.
├── generate.py                                  # Generation entry point
├── generate/
│   └── utils.py                                 # EES and other custom logits processors
├── evaluation.py                                # Evaluation entry point
├── lm_eval/                                     # Local task and evaluation utilities
├── eval_metric/                                 # Metric implementations
├── data/                                        # Dataset files
├── data_generate/                               # Prepared data and generation inputs
├── construct_validation_qadataset.py             # QA validation subset construction
├── construct_validation_wikitext.py              # WikiText validation subset construction
├── generate_testresult_with_best_hyperparameter.sh
├── batch_evaluation.sh                          # Historical experiment helper scripts
├── requirements.txt                             # Dependencies for the current snapshot
├── ERRATA.md                                    # Paper errata and dataset-split clarifications
└── LICENSE
```

The task registry in this snapshot includes `commonsense_qa`, `strategy_qa`, and `wikitext103`.

## Environment and data format

The current dependency versions are recorded in [requirements.txt](requirements.txt). The generation script uses PyTorch, Hugging Face Transformers, and CUDA GPUs.

```bash
git clone https://github.com/shuanncai/Entropy-Equilibrium-Sampling.git
cd Entropy-Equilibrium-Sampling
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check that the PyTorch/CUDA installation matches your hardware. End-to-end camera-ready reproduction instructions will be added when the corresponding implementation and experiment configuration are synchronized.

The generation entry point reads JSONL input with an `instructions` field, for example:

```json
{"instructions": "Your prompt here."}
```

It writes JSONL records containing `idx` and `completion`. See [generate.py](generate.py) and [evaluation.py](evaluation.py) for the current interfaces.

## Citation

```bibtex
@misc{cai2026ees,
  title  = {Entropy Equilibrium Sampling: Tuning-Free Truncation for Language Model Decoding},
  author = {Cai, Xiaodong and Lin, Hai and Zhan, Shaoxiong and Luo, Weiqi and Zheng, Hai-Tao and Kim, Hong-Gee and Zhou, Xiuteng and Ma, Chunxia and Yang, Yu},
  year   = {2026},
  note   = {Accepted to EMNLP 2026, Main Conference},
  url    = {https://openreview.net/forum?id=YjnRdRvMG6}
}
```

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
