# 📊 Telecom Churn Analytics via Fuzzy Inference & Computing with Words (CWW)

An advanced, interpretable expert system that models, scores, and explains telecom customer churn risk **without machine learning training loops**. By leveraging **Zadeh’s Fuzzy Set Theory** and **Computing with Words (CWW)** paradigms, the system replaces opaque predictive models with mathematically transparent expert reasoning and natural-language decision support.

---

# 🚀 Key Theoretical Highlights

## Zero-Shot Expert Inference

The pipeline operates entirely as a deterministic expert knowledge base. No gradient descent, parameter fitting, or historical optimization is required. Customer states are evaluated strictly through explicit fuzzy rule structures.

## Continuous Perception Partitions

Instead of rigid thresholds, customer behavior is represented through overlapping fuzzy membership functions:

- Triangular Membership Functions
- Trapezoidal Membership Functions
- Gaussian Membership Functions

This avoids brittle boundary effects associated with the **Sorites Paradox**.

## Certainty-Weighted Mamdani Engine

The inference core implements:

- Mamdani minimum T-norm implication
- Maximum S-norm aggregation
- Certainty Factor (CF) scaling derived from telecom domain expertise

Each rule contributes proportionally to expert confidence.

## Computing with Words (CWW)

Following Zadeh’s **Generalized Constraint Language (GCQ)** framework, the system converts crisp churn risk scores back into linguistic summaries suitable for executive interpretation.

Example:

> “Most new M2M customers exhibit high churn risk.”

---

# 📂 Repository Structure

```plaintext
├── data/
│   ├── processed/
│   └── raw/
│       └── customer_churn_dataset-master.csv
│
├── experiments/
│   ├── exp01_membership_sensitivity.py
│   ├── exp02_defuzz_comparison.py
│   └── exp03_rule_ablation.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_fuzzy_design.ipynb
│   ├── 03_rule_base_analysis.ipynb
│   ├── 04_cww_analysis.ipynb
│   └── 05_evaluation.ipynb
│
├── outputs/
│   └── churn_scored_results.csv
│
├── src/
│   ├── cww/
│   │   ├── summariser.py
│   │   └── truth_evaluator.py
│   │
│   ├── fuzzy/
│   │   ├── defuzzification.py
│   │   ├── membership.py
│   │   ├── operations.py
│   │   └── rule_base.py
│   │
│   └── pipeline/
│       ├── evaluator.py
│       └── preprocessor.py
│
├── config.py
├── main.py
└── README.md
```

---

# 🛠️ Mathematical Implementation Architecture

## 1. Feature Regularization Proxy

**File:** `src/pipeline/preprocessor.py`

To avoid instability for brand-new subscribers where:

```math
Tenure = 0
```

monthly charges are regularized using:

```math
C_{monthly} = \min\left(\frac{TotalCharges}{Tenure + 1}, 120\right)
```

This caps the variable within the Universe of Discourse supremum:

```math
sup(U)=120
```

---

## 2. Certainty-Weighted Inference

**File:** `src/fuzzy/rule_base.py`

Each fuzzy rule combines antecedents using Zadeh’s minimum T-norm:

```math
\alpha_k = \min(\mu_1, \mu_2, ..., \mu_n)
```

The firing strength is then certainty-scaled:

```math
\alpha_k^* = \alpha_k \cdot CF_k
```

The consequent profile is truncated using Mamdani implication:

```math
\mu_{C_k'}(z) = \min(\alpha_k^*, \mu_{C_k}(z))
```

---

## 3. Center of Gravity Defuzzification

**File:** `src/fuzzy/defuzzification.py`

Activated fuzzy surfaces are aggregated using maximum S-norm:

```math
\mu_{agg}(z) = \max_k \mu_{C_k'}(z)
```

The final churn risk scalar is computed via centroid integration:

```math
z^* =
\frac{\int \mu_{agg}(z)\cdot z \, dz}
{\int \mu_{agg}(z)\, dz}
```

where:

```math
z^* \in [0,1]
```

---

## 4. Computing with Words (CWW)

**File:** `src/cww/truth_evaluator.py`

Customer groups are evaluated linguistically using fuzzy quantifiers.

For a population of size `N`:

```math
r = \frac{1}{N}\sum_{i=1}^{N}\mu_R(z_i^*)
```

The resulting truth density is mapped into linguistic quantifiers:

- Few
- Some
- Many
- Most

using piecewise linear ramp functions.

---

# ⚙️ Setup & Installation

## Clone the Repository

```bash
git clone https://github.com/your-username/telecom-fuzzy-cww.git
cd telecom-fuzzy-cww
```

---

## Install Dependencies

Python ≥ 3.10 recommended.

```bash
pip install numpy pandas scikit-fuzzy matplotlib seaborn tqdm scikit-learn jupyter
```

---

## Dataset Placement

Place the dataset here:

```plaintext
data/raw/customer_churn_dataset-master.csv
```

Expected dataset size:

- ~440,833 records

---

# 🕹️ Operational Execution

## Run Full Batch Pipeline

```bash
python main.py
```

This will:

1. Clean and preprocess telecom records
2. Execute fuzzy inference for every customer
3. Generate crisp churn risk scores
4. Save output evaluations
5. Produce CWW linguistic summaries

---

## Run Narrative Notebooks

```bash
jupyter notebook notebooks/
```

Recommended order:

1. `01_eda.ipynb`
2. `02_fuzzy_design.ipynb`
3. `03_rule_base_analysis.ipynb`
4. `04_cww_analysis.ipynb`
5. `05_evaluation.ipynb`

---

# 📈 Example Operational Output

```plaintext
──────────────────────────────────────────────────────────────────────
Segment: M2M | new  (n=12,451, mean risk=0.7412)

  [high  ] most         | truth=0.8521 | prop=0.7140 | █████████████████
  [medium] few          | truth=0.1030 | prop=0.1210 | ██
  [low   ] few          | truth=0.0000 | prop=0.0410 |

  → "Most customers in this segment have high churn risk."

  Operational Directives:
  [*] Escalate to retention specialist immediately.
  [*] Offer a significant discount or free month.
  [*] Schedule a direct outreach call within 48 hours.
──────────────────────────────────────────────────────────────────────
```

---

# 🧪 Experimental Modules

## Membership Sensitivity Analysis

**File:** `experiments/exp01_membership_sensitivity.py`

Stress-tests membership boundary robustness against perturbations.

---

## Defuzzification Benchmarking

**File:** `experiments/exp02_defuzz_comparison.py`

Compares:

- Centroid
- Bisector
- Mean of Maximum (MOM)

methods under identical rule activations.

---

## Rule Ablation Analysis

**File:** `experiments/exp03_rule_ablation.py`

Evaluates system behavior when selected expert rules are removed.

---

# 📊 Evaluation Metrics

The evaluation notebook includes:

- ROC-AUC
- Confusion Matrices
- Segment-Level Risk Density
- Membership Coverage Statistics
- Linguistic Truth Calibration

Although the system is non-parametric, conventional predictive metrics are still used for benchmarking against supervised baselines.

---

# 🧠 Core Conceptual Advantages

| Traditional ML | Fuzzy-CWW System |
|---|---|
| Black-box inference | Fully interpretable |
| Requires training data | Zero-shot reasoning |
| Hard decision boundaries | Continuous perception modeling |
| Opaque probabilities | Linguistic explanations |
| Gradient optimization | Expert-defined logic |

---

# 🎓 Academic Foundations

## Foundational Literature

### Zadeh, L. A. (1965)

**“Fuzzy Sets”**  
*Information and Control, 8(3), 338–353.*

Introduced fuzzy set theory and graded membership.

---

### Shortliffe, E. H., & Buchanan, B. G. (1975)

**“A Model of Inexact Reasoning in Medicine”**  
*Mathematical Biosciences, 23(3–4), 351–379.*

Origin of Certainty Factors in expert systems.

---

### Mamdani, E. H., & Assilian, S. (1975)

**“An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller”**  
*International Journal of Man-Machine Studies, 7(1), 1–13.*

Introduced Mamdani fuzzy inference.

---

### Zadeh, L. A. (1999)

**“From Computing with Numbers to Computing with Words”**  
*IEEE Transactions on Circuits and Systems, 45(1), 105–119.*

Formalized the CWW paradigm.

---

# 📌 Future Extensions

Potential future research directions include:

- Type-2 Fuzzy Logic Systems
- Adaptive Neuro-Fuzzy Hybridization
- Dynamic Temporal Churn Modeling
- Explainable Multi-Objective Retention Planning
- Real-Time Streaming Inference APIs

---

# 📜 License

MIT License

---



---
