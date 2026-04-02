# RecSys Baby eCommerce

A recommender system for baby products. This project demonstrates a complete machine learning pipeline for generating recommendations, from exploratory data analysis (EDA) and data preprocessing to retrieval (candidate generation), ranking, and final evaluation.

## Project Structure

This repository follows a sequential notebook structure, which is ideal for step-by-step execution and understanding the data science workflow of this project:

```text
.
├── data/                       # Contains dataset files and saved models (.pkl, .txt)
├── notebooks/                  # Sequential Jupyter Notebooks
│   ├── 1_eda.ipynb                     # Exploratory Data Analysis
│   ├── 2_data_preprocessing.ipynb      # Data cleaning and preprocessing
│   ├── 3.1_retrieval_train.ipynb       # Candidate generation (Training)
│   ├── 3.2_retrieval_validation.ipynb  # Candidate generation (Validation)
│   ├── 3.3_retrieval_test.ipynb        # Candidate generation (Testing)
│   ├── 4.1_feature_engineer_train.ipynb# Feature extraction (Training)
│   ├── 4.2_feature_engineer_validation.ipynb
│   ├── 4.3_feature_engineer_test.ipynb
│   ├── 5.1_ranker.ipynb                # Ranking model (LightGBM)
│   ├── 5.2_ranker_refit.ipynb          # Refitting the ranker
│   ├── 6.1_final_test.ipynb            # Evaluation and Final Testing
│   ├── 6.2_final_test_refit.ipynb      # Final Test Refit
│   ├── 7_split_warm_cold_user.ipynb    # Analyzing warm vs. cold start users
│   └── 8_final_submission.ipynb        # Final submission generation
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd RecSys_Baby_eCommerce
   ```

2. **Install requirements:**
   I recommend using a virtual environment (e.g., `venv` or `conda`):
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Requirements:**
   Due to GitHub file size limits, the raw `.parquet` files are ignored via `.gitignore` and are not provided in this repository. Specifically, the `candidates_gt_users.parquet` file exceeds the 100MB limit. Ensure you download the raw data and place it inside the `data/` directory before running the notebooks.

## Usage

Start your Jupyter Notebook environment:
```bash
jupyter notebook
```

Navigate to the `notebooks/` directory and execute the notebooks in numerical order (starting from `1_eda.ipynb` to `8_final_submission.ipynb`) to reproduce the complete pipeline.
