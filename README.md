# Multi-Class Kernel SVM Classification Using Five Optimizers with Momentum

## 1. Project Overview
- Classification of wheat seeds into three classes based on seven geometric features.
- why svm? - Supervised learning algorithm, Finds the optimal decision boundary between classes ,Maximizes the margin to improve generalization.
- - RBF Kernel: Handles non-linear relationships.
- One-vs-Rest (OvR): Handles multi-class classification.

This project implements multi-class classification on the **Wheat Seeds** dataset using a **One-vs-Rest (OvR) Radial Basis Function (RBF) Kernel Support Vector Machine (SVM)** written from scratch in NumPy. Five independent Jupyter notebooks compare five first-order optimization algorithms with momentum under identical stratified splits, preprocessing, kernel representation, and validation-only hyperparameter selection.

## 2. Dataset

- **Kaggle Source:** [Seeds Dataset (rwzhang/seeds-dataset)](https://www.kaggle.com/datasets/rwzhang/seeds-dataset)
- **Original UCI Reference:** [UCI Seeds Dataset](https://archive.ics.uci.edu/dataset/236/seeds) (Charytanowicz et al., 2010; verified exact match across all `210 × 8` values)
- **Location:** `data/seeds_dataset.txt` (headerless, tab-delimited)
- **Dimensions & Classes:** `210` samples, `7` continuous geometric features measured via soft X-ray imaging (`area`, `perimeter`, `compactness`, `kernel_length`, `kernel_width`, `asymmetry_coeff`, `kernel_groove_length`), and `3` balanced wheat varieties (`70` samples each):
  - Class `1`: **Kama** (`70`)
  - Class `2`: **Rosa** (`70`)
  - Class `3`: **Canadian** (`70`)
  - no class impalnce (balanced dataset) 

## 3. Data Preprocessing & Splitting
- **Audit:** `0` missing values, `0` non-finite values, `0` exact duplicate rows, `0` duplicate feature vectors, and `0` conflicting labels. All `210` original samples and all `7` input features are retained.
- **Stratified Split (`seed = 42`):** 70% Training (`147`), 15% Validation (`31`), 15% Testing (`32`), with zero index overlap and balanced class representation across every split:
  - **Train (`147`):** `49` Kama, `49` Rosa, `49` Canadian
  - **Validation (`31`):** `11` Kama, `10` Rosa, `10` Canadian
  - **Test (`32`):** `10` Kama, `11` Rosa, `11` Canadian
- **Scaling:** `StandardScaler`  is fitted strictly on the Training set and applied to Validation and Test sets to prevent data leakage, RBF kernal based on distance between data points.

## 4. Multi-Class RBF Kernel SVM Methodology

### RBF Kernel & Exact Finite Training-Span Representation
-RBF Kernel:Used to measure similarity between data points and create non-linear decision boundaries.
$$K(x, z) = \exp\!\left(-\gamma \|x - z\|_2^2\right), \qquad ***\gamma = 0.2$$

By the Representer Theorem, each class decision function lies in the span of the training kernels. Computing the eigendecomposition of the symmetrized positive semidefinite training Gram matrix $K = U D U^\top$ (retaining eigenvalues $> 10^{-12}\lambda_{\max}$, numerical rank `147/147`, relative Gram reconstruction error $8.619 \times 10^{-15}$) defines:
$$Z_{\text{train}} = U D^{1/2}, \qquad Z(x) = K(x, X_{\text{train}}) U D^{-1/2}.$$

-Built the Kernel Matrix using training data only. With $\alpha_c = U D^{-1/2} w_c$, the decision function $f_c(x) = Z(x)w_c + b_c = K(x, X_{\text{train}})\alpha_c + b_c$ and regularizer $\|w_c\|_2^2 = \alpha_c^\top K \alpha_c$ are mathematically equivalent to the exact RKHS RBF Kernel SVM (verified numerically across all five notebooks: max score equivalence error $\le 1.38 \times 10^{-14}$, max regularizer equivalence error $\le 2.43 \times 10^{-12}$). The kernel basis is constructed strictly from Training samples, and Test projections are computed only after validation selection.

### One-vs-Rest (OvR) Strategy, Hinge Loss & Subgradients
Three independent binary RBF Kernel SVMs are trained, one per class $c \in \{1, 2, 3\}$, with binary targets $y_i^{(c)} = +1$ if $y_i = c$ and $-1$ otherwise, and independent parameters $(w_c, b_c)$ and optimizer states. Multi-class predictions map the three scores to the original class labels via:
$$\hat{y}(x) = \arg\max_{c \in \{1, 2, 3\}} f_c(x) \in \{1, 2, 3\}.$$
***Each classification shows decision score .
Mean OvR Hinge Loss is reported separately from the regularized training objective ($\lambda = 0.001$):
$$L_{\text{OvR}} = \frac{1}{3m}\sum_{c=1}^{3}\sum_{i=1}^{m}\max\!\bigl(0,\, 1 - y_i^{(c)} f_c(x_i)\bigr), \qquad J_{\text{OvR}} = \frac{1}{3}\sum_{c=1}^{3}\left(\frac{\lambda}{2}\|w_c\|_2^2 + L_{\text{hinge}}^{(c,\text{train})}\right).$$

For a batch $B$ and active margin indicator $a_i^{(c)} = \mathbf{1}[y_i^{(c)} f_c(x_i) < 1]$, the unregularized-bias subgradients for classifier $c$ are:
$$g_{w_c} = \lambda w_c - \frac{1}{|B|}\sum_{i \in B} a_i^{(c)} y_i^{(c)} Z_i, \qquad g_{b_c} = -\frac{1}{|B|}\sum_{i \in B} a_i^{(c)} y_i^{(c)}.$$

Analytical subgradients were verified against central finite differences at differentiable points across all three classifiers (max absolute error $1.868 \times 10^{-10}$), and converged solutions closely match an independent `sklearn.svm.SVC` OvR benchmark ($C = 1/(n_{\text{train}}\lambda) \approx 6.8027$, mean regularized training objective `0.053622`).

## 5. Hyperparameter Selection & Five Optimizers with Momentum
Common model hyperparameters were selected strictly o** Validation data from a predefined screening grid ($\gamma \in \{0.05, 0.1, 0.2, 0.5\}$, $\lambda \in \{0.001, 0.005, 0.01, 0.05\}$, mini-batch size $\in \{16, 32\}$, epochs $\in \{100, 150, 200\}$), choosing $\gamma = 0.2$, $\lambda = 0.001$, `EPOCHS = 200`, and `MINI_BATCH_SIZE = 16` (`9` full batches of `16` plus `1` final incomplete batch of `3`, yielding `10` updates per epoch per classifier). Each notebook selects its learning rate strictly on Validation data using **Macro Validation F1** as primary criterion, **Validation Mean OvR Hinge Loss** as tie-breaker, and smallest learning rate secondarily high validation macro F1 .

| Notebook | Optimizer | Momentum Mechanism | Batch Size | Updates / Classifier | Total Updates (3 OvR) |
|---|---|---|---:|---:|---:|
| `notebooks/01_batch_gd.ipynb` | Batch Gradient Descent | Heavy-ball ($\mu = 0.9$) | 147 | 200 | 600 |
| `notebooks/02_sgd.ipynb` | Stochastic Gradient Descent | Heavy-ball ($\mu = 0.9$) | 1 | 29,400 | 88,200 |
| `notebooks/03_mini_batch_gd.ipynb` | Mini-Batch Gradient Descent | Heavy-ball ($\mu = 0.9$) | 16 | 2,000 | 6,000 |
| `notebooks/04_rmsprop.ipynb` | RMSprop | Heavy-ball ($\mu = 0.9$), $\rho = 0.9$, $\varepsilon = 10^{-8}$ | 16 | 2,000 | 6,000 |
| `notebooks/05_adam.ipynb` | Adam | Built-in 1st moment ($\beta_1 = 0.9, \beta_2 = 0.999, \varepsilon = 10^{-8}$) | 16 | 2,000 | 6,000 |

Every optimizer initializes all three OvR classifiers at zero with independent parameter vectors, biases, optimizer states, step counters, and shuffle streams, reset cleanly across every learning-rate trial.

## 6. Evaluation Metrics
Each notebook reports Training, Validation, and Test **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-score**, **Mean OvR Hinge Loss**, Training **Regularized Objective**, per-class Test metrics (`Kama`, `Rosa`, `Canadian`), a **3×3 Test Confusion Matrix** ordered `Kama`, `Rosa`, `Canadian`, parameter updates, and wall-clock training time.

## 7. Final Optimizer Comparison (Primary Split, Seed = 42)

| Rank | Optimizer | LR | Momentum | Val F1 | Val Loss | Test Acc | Test Prec | Test Rec | Test F1 | Test Loss | Train Obj | Total Updates | Time (s) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Adam** | 0.005 | 0.9 (Adam $\beta_1$) | 0.934921 | **0.090986** | 0.812500 | 0.823077 | 0.809091 | 0.811111 | 0.280643 | 0.058511 | 6,000 | 5.059 |
| 2 | RMSprop | 0.01 | 0.9 (heavy-ball) | 0.934921 | 0.092376 | 0.812500 | 0.811111 | 0.809091 | 0.808903 | 0.261502 | 0.060981 | 6,000 | 4.408 |
| 3 | Mini-Batch GD | 0.2 | 0.9 (heavy-ball) | 0.934921 | 0.103090 | 0.781250 | 0.778632 | 0.775758 | 0.774018 | 0.264263 | 0.060391 | 6,000 | 4.345 |
| 4 | Batch GD | 0.8 | 0.9 (heavy-ball) | 0.934921 | 0.107772 | 0.812500 | 0.811111 | 0.809091 | 0.808903 | 0.280648 | 0.054891 | 600 | 3.977 |
| 5 | SGD | 0.005 | 0.9 (heavy-ball) | 0.934921 | 0.107984 | 0.812500 | 0.811111 | 0.809091 | 0.808903 | 0.283103 | 0.056165 | 88,200 | 11.138 |

All five optimizers tied on Validation Accuracy (`0.935484`) and Macro Validation F1 (`0.934921`), matching the independent `sklearn.svm.SVC` OvR reference (`Val F1 = 0.934921`, `Test Acc = 0.812500`, `Test F1 = 0.808903`, `Train Obj = 0.053622`). All 17 plots (5 loss curves, 5 3×3 confusion matrices, and 7 comparison charts) are saved in `results/plots/`.

### Best Optimizer & Justification
**Adam (`LR = 0.005`)** ranks first strictly under the validation-only selection protocol: while all five optimizers tied on Macro Validation F1 (`0.934921`), Adam achieved the lowest Validation Mean OvR Hinge Loss (`0.090986`) with `6,000` total updates (`5.059 s`), and also recorded the highest Test Macro F1 (`0.811111`) on the primary split ** least validation loss high macro f1 score least time.

## 8. Five-Seed Robustness Summary & Methodological Limitations
Repeating the identical validation-only pipeline across five predefined random seeds (`42, 0, 7, 123, 2024`) without retuning demonstrates consistent generalization matching the exact `sklearn.svm.SVC` OvR benchmark:

| Optimizer | Val F1 (Mean ± Std) | Val Loss (Mean ± Std) | Test Accuracy (Mean ± Std) | Test F1 (Mean ± Std) | Test Loss (Mean ± Std) |
|---|---:|---:|---:|---:|---:|
| Batch GD | 0.935839 ± 0.045004 | 0.116202 ± 0.050887 | 0.881250 ± 0.067748 | 0.878090 ± 0.071047 | 0.150869 ± 0.095577 |
| SGD | 0.935839 ± 0.045004 | 0.116825 ± 0.049857 | 0.887500 ± 0.071943 | 0.884624 ± 0.075502 | 0.150481 ± 0.097405 |
| Mini-Batch GD | 0.935839 ± 0.045004 | 0.115979 ± 0.050045 | 0.893750 ± 0.084433 | 0.890814 ± 0.087557 | 0.148271 ± 0.091126 |
| RMSprop | 0.935839 ± 0.045004 | 0.114104 ± 0.052128 | 0.881250 ± 0.067748 | 0.878090 ± 0.071047 | 0.149164 ± 0.088482 |
| Adam | 0.935839 ± 0.045004 | 0.113325 ± 0.051767 | 0.887500 ± 0.071943 | 0.885065 ± 0.074952 | 0.151362 ± 0.097516 |
| *`sklearn.svm.SVC` (Reference)* | *0.929519 ± 0.047083* | *0.119484 ± 0.054641* | *0.881250 ± 0.067748* | *0.878090 ± 0.071047* | *0.156162 ± 0.094179* |

**Methodological Limitations:**
- With `210` total samples (`n_val = 31`, `n_test = 32`), each individual misclassified kernel shifts split accuracy by `~3.1%–3.2%`, producing noticeable split-to-split variance (`81.25%` on seed `42` up to `96.88%–100%` on seed `2024`, confirmed identically by `sklearn.svm.SVC`).
- Shared $\gamma = 0.2$ and $\lambda = 0.001$ were chosen from a small discrete validation grid for fair comparison across optimizers and are not claimed globally optimal.
- Fixed `200`-epoch budgets correspond to different parameter-update counts (`600` vs. `6,000` vs. `88,200`) and runtimes, and reported wall-clock training times include per-epoch validation logging overhead under single-threaded BLAS.
- One-vs-Rest trains three independent binary SVMs without joint multi-class margin coupling (unlike Crammer–Singer multi-class hinge loss), though it preserves direct correspondence with the verified binary RBF Kernel SVM formulation.

## 9. Installation & Execution

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open any of the five notebooks in `notebooks/` (`01_batch_gd.ipynb` through `05_adam.ipynb`) and run **Kernel → Restart & Run All**. Each notebook is completely self-contained, loads `data/seeds_dataset.txt` via relative paths, and saves its convergence curve and 3×3 confusion matrix to `results/plots/`.
23\12 
