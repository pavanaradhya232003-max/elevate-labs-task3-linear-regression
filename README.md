# Elevate Labs AI & ML Internship — Task 3: Linear Regression

## Objective
Implement and evaluate **Simple Linear Regression** and **Multiple Linear Regression** models to predict continuous target values, visualize the regression fit, and interpret model coefficients.

---

## Tools & Libraries Used
- **Python 3**
- **Pandas** — Data loading, cleaning, and feature encoding
- **NumPy** — Numerical operations and sorting predictions for plotting
- **Scikit-learn** — Train-test splitting, `LinearRegression` modeling, and evaluation metrics
- **Matplotlib** — Visualizing the regression line against actual test data

---

## Project Workflow
1. **Data Preprocessing:** Loaded the dataset (`Housing.csv`), checked for missing values, mapped binary categorical features (`yes`/`no` to `1`/`0`), and one-hot encoded multi-category columns.
2. **Train-Test Split:** Split the dataset into training (80%) and testing (20%) sets (`random_state=42`).
3. **Model Training:**
   - **Simple Linear Regression:** Trained using a single primary predictor (`area` vs. `price`).
   - **Multiple Linear Regression:** Trained using all available preprocessed features.
4. **Evaluation:** Evaluated both models on the test set using **MAE**, **MSE**, and **$R^2$ Score**.
5. **Visualization & Interpretation:** Plotted the best-fit regression line for the simple linear regression model and analyzed feature coefficients.

---

## Model Results

| Model | MAE | MSE | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| Simple Linear Regression (`area`) | *<Your MAE>* | *<Your MSE>* | *<Your $R^2$>* |
| Multiple Linear Regression (All Features) | *<Your MAE>* | *<Your MSE>* | *<Your $R^2$>* |

---

## How to Run
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>