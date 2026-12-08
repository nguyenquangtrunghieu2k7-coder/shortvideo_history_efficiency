# NOTATION.md — Authoritative Mathematical Notation Registry

This registry defines the canonical symbols, LaTeX macros (declared in `preamble.tex`), and accounting distinctions used throughout the technical report. Symbols may be extended in later batches when verified against source code, provided existing symbols remain consistent.

## 1. Core Symbols

| Symbol | LaTeX Macro | Type / Domain | Meaning | First Expected Use |
|---|---|---|---|---|
| $u$ | `\usr` | Index / ID | Target user | Ch. 2 / Ch. 3 |
| $c$ | `\cand` | Index / ID | Candidate short-video item being scored | Ch. 2 / Ch. 3 |
| $t$ | `\ts` | Timestamp (UTC) | Target evaluation/serving timestamp | Ch. 3 |
| $H_u(t)$ | `\hist` | Ordered sequence | Causal behavioral history available for user $u$ strictly prior to $t$, i.e., within $[t - 24\text{ h}, t)$ capped at 2,048 events | Ch. 3 |
| $N$ | `\Nlen` | Integer ($\ge 0$) | Original available history length, $N = \lvert H_u(t) \rvert$ | Ch. 3 |
| $K$ | `\Kbud` | Integer ($\ge 0$) | Nominal selected history budget (e.g., $K \in \{0, 1, 5, \dots, 2048\}$) | Ch. 3 / Ch. 4 |
| $K_{\mathrm{eff}}$ | `\Keff` | Integer ($0 \le K_{\mathrm{eff}} \le N$) | Effective selected history length realized for a request (for recent-$K$, $K_{\mathrm{eff}} = \min(K, N)$) | Ch. 3 / Ch. 4 |
| $\theta$ | `\rparam` | Parameter vector | Frozen shared parameters of the Shared Behavioral Ranker | Ch. 3 / Ch. 4 |
| $\pi$ | `\policy` | Policy mapping | History-management policy selecting retrieval/truncation action(s) | Ch. 3 / Ch. 4 |
| $\alpha$ | `\prefw` | Scalar ($\in [0, 1]$) | Operator quality preference weight governing quality–resource trade-off | Ch. 3 / Ch. 4 |

## 2. Reserved Extension Symbols (To Be Verified Against Source Code in Batch 03/04)

The following placeholders indicate quantities that will be formally registered only after direct verification against `src/integration/m4_ranker.py`, `src/integration/m4_behavior.py`, `src/integration/global_policy.py`, and `src/integration/m5_selector.py`:

- Ranker scoring function $f_\theta(u, c, \tilde{H})$ and predicted probability $\hat{y} \in (0, 1)$.
- Embedding dimension $d = 32$ and attention head count $h = 2$.
- Policy action set $\mathcal{A}$ and deterministic mixture probabilities $p_a$ for Global History Policy.
- Surrogate quality loss (binary cross-entropy / regret) and normalized resource index components.

## 3. Mandatory Accounting Distinctions

Every equation, table, and prose claim must preserve the following distinctions without conflation:

1. **Token counts:**
   - *Nominal budget* ($K$): configured cap requested by a policy action.
   - *Effective history length* ($K_{\mathrm{eff}}$): selected sequence length after clamping to $N = \lvert H_u(t) \rvert$.
   - *Physically retrieved (read) tokens*: number of history token rows read from storage (differs from $K_{\mathrm{eff}}$ under eager retrieval).
   - *Model input tokens*: number of tokens entering the ranker attention layer (differs from read tokens under post-retrieval pruning or token merging).
2. **Byte counts:**
   - *Compact summary payload*: summary rows read $\times 48\text{ bytes}$ under compatible INT8 accounting.
   - *Logical bytes*: modeled/counted logical retrieval payload (token payload plus summary payload where read).
   - *Actual RPC bytes*: HTTP/JSON storage RPC body bytes measured in remote storage network-emulation benchmarks.
   - *Physical I/O*: OS/disk-level reads/writes (not directly metered in warm-cache single-host SQLite trials).
3. **Compute counts:**
   - *Linear MACs*: modeled/counted multiply-accumulate operations in linear/attention layers of the ranker.
   - *Complete FLOPs*: full floating-point operation count including nonlinearities, normalization, and selector/runtime overhead (not approximated by linear MACs alone).
4. **Statistical estimates:**
   - *Validation expectations*: policy-selection objectives and expected resource budgets calibrated on validation data.
   - *Realized test results*: empirical quality and resource quantities observed on the frozen evaluation cohort.
   - *Problem formulation vs. implemented objective*: keep general mathematical problem statements distinct from exact source-code objectives.

## 4. Presentation Rules

- Define every symbol near its first appearance in prose.
- Keep equation explanations integrated into surrounding paragraphs rather than long bulleted symbol glossaries.
- Reference equations uniformly using `\cref{eq:...}`.

