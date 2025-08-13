# Statistical Modeling and Simulation Labs

This repository contains a series of statistical modeling exercises, simulations, and visualizations using Python.  
The code demonstrates how to use **pandas**, **statsmodels**, **scikit-learn**, and **SciPy** to analyze real datasets and explore theoretical properties of probability distributions.

## Contents

### 1. Logistic Regression on Wine Quality Data
- **Dataset:** `winequalityN.csv`
- Preprocesses wine data, removing missing values and creating a binary target variable (`acceptable`).
- Performs:
  - Correlation analysis for good vs. bad wines.
  - Logistic regression using `statsmodels.Logit` to identify significant covariates.
  - Generalized Linear Models (GLMs) with different link functions (Logit, Probit, Cauchit, Cloglog) and AIC comparison.
  - Model transformations (log and squared alcohol terms) to check improvement.
  - ROC curve and AUC metrics for selected models.

### 2. Exam Score Analysis with OLS Regression
- **Dataset:** `exams.csv`
- Computes correlations among `math score`, `reading score`, and `writing score`.
- Uses **Ordinary Least Squares (OLS)** to:
  - Test significance of predictors.
  - Determine optimal linear combination of reading and writing to predict math scores.
  - Explore how categorical predictors (gender, race/ethnicity, parental education) affect performance.
  - Encode education level numerically and refit models.

### 3. GLM Formulas and Model Selection
- Compares different predictor combinations using AIC.
- Implements GLMs with `statsmodels.formula.api`.

### 4. Simulation Studies
#### Central Limit Theorem (CLT)
- Verifies CLT for **Exponential** and **Pareto** distributions by simulating sample means.
- Shows histograms converging to normality as `n` increases.

#### Extreme Value Theory
- Simulates maxima of Exponential distributions.
- Demonstrates convergence of maxima (after shifting by `log(n)`) to the **Gumbel distribution**.

#### Heavy-Tailed Distributions (Cauchy)
- Demonstrates how the sample mean of a **Cauchy distribution** does **not converge** (no finite mean/variance).
- Compares simulated means with standard normal and Cauchy PDFs.

## Dependencies
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `statsmodels`
- `scikit-learn`
- `scipy`

Install via:
```bash
pip install numpy pandas matplotlib seaborn statsmodels scikit-learn scipy

# 1. Clone the repository
git clone https://github.com/your-username/statistical-modeling-labs.git
cd statistical-modeling-labs

# 2. Ensure the datasets winequalityN.csv and exams.csv are in the working directory

# 3. Run the scripts cell by cell (e.g. in Jupyter Notebook) or as Python files
python your_script.py

# Key Learning Outcomes:
# - Logistic regression and GLM modeling in Python.
# - Model selection using p-values, AIC, and ROC/AUC.
# - Effect of variable transformations on model fit.
# - Using OLS for correlation and predictive modeling.
# - Practical demonstrations of CLT, Extreme Value Theory, and heavy-tailed distributions.
