# 🎓 Learning Path Recommendation System

A personalized learning path recommender for interns, built with **Collaborative Filtering (Matrix Factorization)**. The system analyses past intern learning patterns and course metadata to suggest the most relevant next courses for each intern.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Objective** | Recommend personalized learning paths for interns |
| **Model Type** | Collaborative Filtering — Matrix Factorization (SGD) |
| **Data** | Synthetic intern–course interaction data + course metadata |
| **Outcome** | Top-N course recommendations per intern, role-aware |

---

## 🏗️ Architecture

```
learning-path-recommendation/
│
├── main.py                   # Entry point — run the full pipeline
│
├── src/
│   ├── data_generator.py     # Synthetic data: interns, courses, interactions
│   ├── model.py              # Matrix Factorization model (SGD + biases)
│   └── recommender.py        # End-to-end pipeline + plots
│
├── data/                     # Auto-generated CSVs
│   ├── interns.csv
│   ├── courses.csv
│   └── interactions.csv
│
├── models/
│   └── mf_model.pkl          # Serialised trained model
│
├── outputs/                  # Plots & batch recommendations
│   ├── training_loss.png
│   ├── rating_dist.png
│   ├── category_dist.png
│   └── all_recommendations.csv
│
├── tests/
│   └── test_system.py        # Unit tests (pytest)
│
└── requirements.txt
```

---

## 🧠 How It Works

### Matrix Factorization (Collaborative Filtering)

The intern–course rating matrix **R** (shape `n_interns × n_courses`) is factorised into two lower-rank matrices:

```
R ≈ P × Qᵀ
```

where:
- **P** — intern latent factor matrix `[n_interns × k]`
- **Q** — course latent factor matrix `[n_courses × k]`
- **k** — number of latent factors (default `15`)

A **predicted rating** is computed as:

```
r̂(u,i) = μ + b_u + b_i + P_u · Q_iᵀ
```

| Symbol | Meaning |
|--------|---------|
| `μ` | Global mean rating |
| `b_u` | Intern bias |
| `b_i` | Course bias |
| `P_u · Q_iᵀ` | Latent factor dot product |

Parameters are optimised with **Stochastic Gradient Descent (SGD)** and L2 regularisation.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Train RMSE | ~0.57 |
| Test RMSE | ~0.94 |
| Test MAE | ~0.80 |
| Interns | 100 |
| Courses | 15 |
| Interactions | ~549 |
| Matrix Sparsity | ~63% |

### Training Loss

![Training Loss](outputs/training_loss.png)

### Category Recommendations by Role

![Category Distribution](outputs/category_dist.png)

### Rating Distribution

![Rating Distribution](outputs/rating_dist.png)

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/learning-path-recommendation.git
cd learning-path-recommendation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
python main.py
```

This will:
1. Generate synthetic data (`data/`)
2. Train the Matrix Factorization model
3. Print sample recommendations for 3 interns
4. Save batch recommendations & plots (`outputs/`)
5. Persist the model (`models/mf_model.pkl`)

---

## 🧪 Tests

```bash
python -m pytest tests/ -v
```

Tests cover:
- Data generation (counts, ranges, duplicates)
- Model training (shapes, convergence)
- Prediction bounds (1–5 stars)
- Recommendation logic (exclusion of seen courses, sorted output)

---

## 💡 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SGD over ALS | Simpler, memory-efficient, easy to extend |
| Bias terms | Captures per-intern and per-course rating offsets |
| Role-aware synthetic data | Simulates realistic preference patterns |
| Pickle serialisation | Fast, dependency-free model persistence |

---

## 🔭 Future Work

- [ ] Hybrid model: combine CF with content-based (course skills, level)
- [ ] Implicit feedback: weight by `completion_pct` and `time_spent_hrs`
- [ ] Neural CF (NCF): replace dot product with MLP layers
- [ ] REST API with FastAPI for production serving
- [ ] A/B testing framework for recommendation quality

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7+-11557c)

---

## 👤 Author

Built as part of an ML internship project. Contributions and feedback welcome!

---

## 📄 License

MIT License — free to use, modify, and distribute.
