# RecSys Baby eCommerce

A high-performance, two-stage recommender system designed for a massive baby product eCommerce platform. This project implements a complete machine learning pipeline—from exploratory data analysis to a sophisticated LightGBM-based ranking model—capable of serving personalized recommendations to over 4.5 million users.

---

## 1. The Problem
E-commerce platforms specialized in baby products (diapers, milk, toys) face unique challenges:
*   **High User Volume:** Managing and predicting for over 4.5 million active customers.
*   **Repurchase vs. Discovery:** Users frequently repurchase "essential" items (like milk) while also needing to discover new products as their children grow (step-based progression).
*   **Data Scale:** Handling millions of transaction records across diverse categories and brands.

The goal of this project is to generate a personalized **Top-10** recommendation list for each user, optimizing for both relevance and conversion.

## 2. The Method & Mathematics

### The Pipeline Architecture
We employ a **Two-Stage Recommender System** to handle the scale and complexity:
1.  **Retrieval (Candidate Generation):** Filters the vast item catalog down to a manageable subset of potential candidates using historical affinity and item popularity.
2.  **Ranking (Scoring):** A sophisticated Gradient Boosted Decision Tree (GBDT) model scores each candidate based on hundreds of feature combinations.

### Feature Engineering & Math
The core of our predictive power lies in **Snapshot Features** (Point-in-Time statistics):
*   **User Affinity:** Brand and category loyalty ratios.
*   **Temporal Logic:** Days since last purchase, months on platform (cohort analysis).
*   **Milk Step Logic:** Tracking user progression through age-specific milk products.
*   **Smart Sampling:** During training, we use a ratio of **1 Positive : 20 Random : 5 Hard Negatives** to ensure the model learns to distinguish between similar items.

**Optimization Metrics:**
*   **Precision@K:** Measures the proportion of recommended items that were actually purchased.
*   **nDCG@K:** (Normalized Discounted Cumulative Gain) which accounts for the position of relevant items in order of relevance.

## 3. Results & Performance
The model was validated on over 2.5 million users with the following final test results:

| Metric | Result |
| :--- | :--- |
| **Precision@10 (Including Repurchases)** | **~8.82%** |
| **Precision@10 (New Discovery)** | **~1.58%** |
| **Inference Scale** | **2,569,978 Users** |

The system successfully identifies repeat purchase patterns and baby-growth-driven transitions with high efficiency.

---

## 4. Project Structure
The repository is organized into a sequential pipeline of Jupyter Notebooks:

```text
.
├── src/                        # Modular Python logic (metrics, features, utils)
├── data/                       # Predicted candidates and saved models (.pkl, .parquet)
├── notebooks/                  # Sequential execution pipeline
│   ├── 1_eda.ipynb              # Exploratory Data Analysis
│   ├── 2_preprocessing.ipynb    # Data cleaning
│   ├── 3.x_retrieval.ipynb      # Candidate Generation
│   ├── 4.x_feature_engineer.ipynb # Point-in-time statistics
│   ├── 5.x_ranker.ipynb         # LightGBM Model Training
│   ├── 6.x_final_test.ipynb     # Evaluation & Metrics
│   └── 8_submission.ipynb       # Generation of final results
└── config.yaml                 # Centralized hyperparameters
```

## 5. How to Run

### Setup & Installation
1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd RecSys_Baby_eCommerce
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Data Requirements:**
    Place the raw `.parquet` transaction files in `data/raw/`. Note that large data files are excluded via `.gitignore`.

### Execution
Launch Jupyter and execute notebooks in numerical order (1 through 8). Each notebook outputs artifacts consumed by the next stage in the pipeline.

```bash
jupyter notebook
```
