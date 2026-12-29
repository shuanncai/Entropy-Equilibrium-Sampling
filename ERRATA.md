# Errata and Clarifications

This document records post-publication corrections and clarifications for the paper:

> **Entropy Equilibrium Sampling: Tuning-Free Truncation for Language Model Decoding**  
> Xiaodong Cai, Hai Lin, Shaoxiong Zhan, Weiqi Luo, Hai-Tao Zheng, Hong-Gee Kim, Xiuteng Zhou, Chunxia Ma, Yu Yang  
> *EMNLP 2026 (Main Conference)* · [OpenReview](https://openreview.net/forum?id=YjnRdRvMG6)

## Summary

| Location | Original Paper | Correction / Clarification |
| --- | --- | --- |
| Table 10 (Appendix J): Eta sampling (`Fixed@τ=0.8` at `τ=0.5`) | `71.84` (`η=6e-4`) | **`77.17`** (`η=6e-4`) |
| Table 10 (Appendix J): Eta sampling transfer drop `Δ` at `τ=0.5` | `−5.32` | **`—` (`0.00` pp)** |
| Section 4.2 & Appendix J text | Baseline methods degrade by 4.6–7.2% when transferred across temperatures | Clarified to apply specifically to **settings where the per-temperature optimal hyperparameter changes** across temperatures (`0.00` pp where optimal hyperparameters coincide) |
| Table 7 (Appendix E): StrategyQA dataset split | `2,290` Train / `490` Test | Clarified that evaluation uses a **custom labeled split** derived from the public StrategyQA training set: **`1,599` Train / `319` Validation / `687` Test** (provided in [`data/strategy_qa/`](data/strategy_qa/)) |

---

## 1. Table 10, Section 4.2, and Appendix J: Eta Sampling Hyperparameter Transfer

In Appendix J (Table 10, *Hyperparameter transfer across temperatures on CommonsenseQA (Llama3.1-8B)*), the validation-selected optimal hyperparameter for Eta sampling is identical at $\tau = 0.5$ and $\tau = 0.8$ ($\eta = 6\times 10^{-4}$).

In the original paper, the `Fixed@τ=0.8` entry for Eta sampling at $\tau = 0.5$ erroneously reported `71.84` ($\Delta = -5.32$ pp). Because both $\tau = 0.5$ and $\tau = 0.8$ select the exact same hyperparameter ($\eta = 6\times 10^{-4}$), evaluating the $\tau=0.8$-optimal hyperparameter at $\tau = 0.5$ corresponds to the identical configuration as `Per-τ optimal` at $\tau = 0.5$ (`77.17%`), with no transfer degradation (`0.00` pp, denoted `—` per the Table 10 caption).

### Corrected Eta Rows in Table 10

| Method | Setting | $\tau = 0.5$ | $\tau = 0.8$ | $\tau = 1.0$ |
| --- | --- | ---: | ---: | ---: |
| **Eta** | Per-$\tau$ optimal | $77.17_{(\eta=6\text{e-}4)}$ | $75.22_{(\eta=6\text{e-}4)}$ | $74.25_{(\eta=4\text{e-}3)}$ |
| | Fixed@$\tau=0.8$ | **$77.17_{(\eta=6\text{e-}4)}$** *(was $71.84$)* | $75.22$ | $67.01_{(\eta=6\text{e-}4)}$ |
| | $\Delta$ | **— (`0.00`)** *(was `−5.32`)* | $0.00$ | **−7.24** |

### Scope Clarification for Section 4.2 and Appendix J

The statement that fixing a baseline's $\tau=0.8$-optimal hyperparameter causes **4.6–7.2 percentage point** accuracy drops at other temperatures applies specifically to the **settings where the optimal hyperparameter changes across temperatures**:

- **Top-$k$ at $\tau = 0.5$**: $k=5$ vs. $k=20$ ($\Delta = -6.00$ pp)
- **Eta at $\tau = 1.0$**: $\eta=6\times 10^{-4}$ vs. $\eta=4\times 10^{-3}$ ($\Delta = -7.24$ pp)
- **Adaptive at $\tau = 0.5$**: $\epsilon=5\times 10^{-4}$ vs. $\epsilon=0.01$ ($\Delta = -4.85$ pp)
- **Adaptive at $\tau = 1.0$**: $\epsilon=5\times 10^{-4}$ vs. $\epsilon=0.01$ ($\Delta = -4.59$ pp)

In the settings where the per-temperature optimal hyperparameter coincides with the $\tau=0.8$ optimum (Top-$k$ at $\tau = 1.0$ with $k=5$, and Eta at $\tau = 0.5$ with $\eta=6\times 10^{-4}$), no transfer degradation occurs (`0.00` pp / `—`).

**Impact on other results:** All EES measurements and all other tables in the paper (Tables 1–6, 8–9, and 11–13) are unaffected.

---

## 2. Table 7 (Appendix E): StrategyQA Custom Labeled Split

Table 7 in Appendix E reports the original StrategyQA dataset statistics (`2,290` Train / `490` Test; Geva et al., 2021). Because the official 490-example StrategyQA test split does not publicly release ground-truth labels, our experiments instead use a **custom labeled split** derived from the publicly labeled StrategyQA training set, included in this repository under [`data/strategy_qa/`](data/strategy_qa/) (and [`data_generate/strategy_qa/`](data_generate/strategy_qa/)):

| File | Split Role | Examples |
| --- | --- | ---: |
| `data/strategy_qa/train.jsonl` | Training pool | **1,599** |
| `data/strategy_qa/validation.jsonl` | Validation subset (20% sampled from `train.jsonl` for hyperparameter tuning) | **319** |
| `data/strategy_qa/test.jsonl` | Evaluation test set | **687** |

All methods (EES and every baseline) were tuned and evaluated on this identical custom split (`319` validation / `687` test).
