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

## 2. Background & Evaluation Symbols (Registered in Batch 03)

| Symbol | Type / Domain | Meaning | First Use |
|---|---|---|---|
| $\tilde{H}$ | Sequence | Processed history sequence supplied to the ranker by policy $\pi$ from $H_u(t)$ | Ch. 2 (§2.1) |
| $y \in \{0, 1\}$ | Binary label | Observed binary engagement label (`long_view` or dataset-specific proxy) | Ch. 2 (§2.1) |
| $z = g_\theta(u, c, \tilde{H})$ | Scalar ($\mathbb{R}$) | Unnormalized ranking score (logit) produced by the ranker | Ch. 2 (§2.1) |
| $\hat{y} = f_\theta(u, c, \tilde{H}) = \sigma(z)$ | Scalar ($(0,1)$) | Predicted engagement probability via logistic sigmoid $\sigma(z) = (1 + e^{-z})^{-1}$ | Ch. 2 (§2.1) |
| $\mathbf{e}_i \in \mathbb{R}^d$ | Vector | Dense $d$-dimensional embedding vector for item $i$ ($d = 32$ in Ch. 4) | Ch. 2 (§2.1) |
| $w_j(\cand, \mathbf{e}_{i_j})$, $\mathbf{p}(\cand, \tilde{H})$ | Scalar / Vector | Conceptual candidate-aware attention weight ($\sum w_j = 1$ for $\Keff > 0$; zero vector for $\Keff = 0$) and aggregated interest vector (renamed from $a_j$ in Batch 04 to avoid collision with action $a \in \mathcal{A}$; exact 2-head equations in Ch. 4 / App. B) | Ch. 2 (§2.1) |
| $s_{+}, s_{-}$ | Scalars ($\mathbb{R}$) | Ranking scores of randomly drawn positive and negative examples in tie-aware AUC: $\Pr(s_{+} > s_{-}) + \tfrac{1}{2}\Pr(s_{+} = s_{-})$ | Ch. 2 (§2.3) |
| $M$, $M_u$, $\mathcal{U}_{\pm}$ | Integers / Set | Total evaluation requests, requests for user $u$, and users having both positive and negative labels | Ch. 2 (§2.3) |
| $\mathrm{AUC}_u$, $\mathrm{gAUC}$, $\mathcal{L}_{\mathrm{BCE}}$ | Scalars | Per-user AUC, request-weighted Group AUC, and mean Binary Cross-Entropy (Log Loss) | Ch. 2 (§2.3) |
| $Q(\pi)$, $C_r(\pi)$, $\succ$ | Scalars / Relation | Policy quality objective (maximize), $r$-th resource cost (minimize), and Pareto dominance | Ch. 2 (§2.3) |

## 2b. Dataset & Problem Formulation Symbols (Registered in Batch 04; Section Refs Updated Batch 05A)

| Symbol | Type / Domain | Meaning | First Use |
|---|---|---|---|
| $\mathcal{E}_u$, $e_i^u = (v_i, t_i)$ | Stream / Event | User $u$'s standard-log interaction stream and individual timestamped item event (item $v_i$, UTC timestamp $t_i$) | Ch. 3 (§3.1) |
| $L_{\max}$, $\mathrm{Recent}_{L_{\max}}(\cdot)$ | Integer / Operator | Maximum causal history length ($L_{\max} = 2{,}048$) and trailing-sequence extractor ordered by $t_i$ (CSV-order tie break) | Ch. 3 (§3.1) |
| $x = (u, c, t, H_u(t))$ | Tuple | Complete ranking request with causal available history | Ch. 3 (§3.3) |
| $a \in \mathcal{A}$, $a_K$, $T_a(x)$ | Action / Set / Map | Discrete history-management action, recent-$K$ action, and resulting processed model-input sequence $\tilde{H} = T_a(x)$ | Ch. 3 (§3.3) |
| $R_{\mathrm{read}}(x, a)$, $R_{\mathrm{model}}(x, a)$ | Integers ($\ge 0$) | Physically retrieved (read) history tokens and model-input attention tokens (distinct from $N$, $K$, $K_{\mathrm{eff}}$) | Ch. 2 (§2.2) / Ch. 3 (§3.3) |
| $B_{\mathrm{logical}}(x, a)$, $C_{\mathrm{MAC}}(x, a)$ | Real / Integer ($\ge 0$) | Logical retrieval payload bytes (raw tokens + optional summaries) and ranker linear multiply-accumulate count | Ch. 2 (§2.2) / Ch. 3 (§3.3) |
| $\mathbf{c}(x, a)$, $\mathcal{D}$, $\Pi$, $\mathcal{A}_{\mathrm{feas}}(x)$ | Vector / Dist. / Sets | Per-request resource vector, reference request distribution, policy class, and per-request feasible action set (hard caps) | Ch. 3 (§3.3) |
| $K_{\max}$, $\bar{B}$ | Integer / Real ($\ge 0$) | Hard per-request history cap vs. expected average read-token budget constraint | Ch. 3 (§3.3) |

### 2c. Proposed Framework & Algorithmic Symbols (Registered in Batch 05B)

| Symbol | Type / Domain | Meaning | First Use |
|---|---|---|---|
| $\mathbf{b}_i, \mathbf{r}_{h(i)} \in \mathbb{R}^{32}$ | Vectors | Frozen train-only PPMI-SVD behavioral vector and learned hashed residual embedding ($\mathbf{e}_i = \mathbf{b}_i + \mathbf{r}_{h(i)}$) | Ch. 4 (§4.2) |
| $h(i)$ | Index map | Residual bucket hash: $h(i) = 1 + ((i - 1) \bmod 32{,}767)$ for $i > 0$, $h(0) = 0$ | Ch. 4 (§4.2) |
| $\mathbf{x}_j, \mathbf{v}_c, \mathbf{v}_u \in \mathbb{R}^{32}$ | Vectors | Historical token representation $\mathbf{e}_{i_j}$, candidate representation $\mathbf{e}_c$, and user embedding ($\usr \bmod 4{,}096$) | Ch. 4 (§4.2) |
| $L_{\mathrm{val}}, T, m_j$ | Integers / Mask | Valid sequence length ($\sum_{j=1}^T m_j$; equals $\Keff$ in recent mode), actual tensor sequence length $T = \max(L_{\mathrm{val}}, 1)$ ($T=1$ masked padding token on empty history), and binary padding mask $m_j \in \{0,1\}$ | Ch. 4 (§4.2) |
| $\rho_j, \boldsymbol{\phi}_j$ | Scalar / Vector | Normalized reverse-rank recency $\rho_j = \log(1 + L_{\mathrm{val}} - j)/\log(2049)$ and 129-D per-token feature | Ch. 4 (§4.2) |
| $\ell_{j,h}, w_{j,h}, \mathbf{p}_h$ | Scalars / Vector | Clipped attention logit ($\in [-20,20]$), masked attention weight (denominator floored at $10^{-8}$; equals $0$ when masked), and 32-D interest vector for head $h \in \{1, 2\}$ | Ch. 4 (§4.2) |
| $L_{\mathrm{model}}, \boldsymbol{\psi}$ | Scalar / Vector | Effective model-token count (sum of detached token weights; $0$ on empty history despite $T=1$) and 225-D prediction-head feature vector | Ch. 4 (§4.2) |
| $\Delta_b, \policy_{\mathrm{ref}}$ | Scalar / Policy | Paired user-cluster bootstrap AUC difference $\mathrm{AUC}_b(\policy) - \mathrm{AUC}_b(\policy_{\mathrm{ref}})$ on replicate $b \in \{1,\ldots,500\}$ | Ch. 5 (§5.3) |
| $\mathcal{K}_0, \mathcal{K}_f$ | Finite sets | Original 8-budget GHP compiler grid $\{0,1,5,10,20,50,100,2048\}$ and hard-cap-filtered feasible subset | Ch. 4 (§4.4) |
| $\bar{n}(k), \bar{\ell}(k), \bar{m}(k)$ | Scalars | Validation-fit calibration means for effective tokens, clipped BCE, and linear MACs at nominal budget $k$ | Ch. 4 (§4.4) |
| $\gamma_1, \gamma_2, \gamma_3$ | Scalars ($\ge 0, \sum=1$) | Normalized resource-cost weights for tokens, logical bytes, and linear MACs (distinct from $w_{j,h}$, $\alpha$, $\lambda_k$) | Ch. 4 (§4.4) |
| $\Delta_{\ell}(k), c(k), J(k)$ | Scalars | Excess validation BCE $\bar{\ell}(k) - \bar{\ell}(2048)$, normalized resource cost, and GHP scalar objective $\alpha\Delta_{\ell}(k)/0.01 + (1-\alpha)c(k)$ | Ch. 4 (§4.4) |
| $\lambda_k, k_a, k_b, p_b$ | Probabilities / Budgets | LP mixture weights, compiled lower/upper nominal budgets, and upper-budget selection probability | Ch. 4 (§4.4) |
| $\mathbf{C}, \mathbf{P}, \mathbf{U}_{d'}, \boldsymbol{\Sigma}_{d'}$ | Matrices | Sparse training co-occurrence matrix ($B_{\mathrm{ctx}}=2{,}048$ hashed context buckets), PPMI matrix, and truncated SVD factors | App. B (§B.2) |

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

