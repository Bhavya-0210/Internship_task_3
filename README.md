# Internship_task_3
Implement and Understand simple and multiple linear regression 
# Task 3: House Price Prediction Using Linear Regression

## Overview of Linear Regression
**Multiple Linear Regression** is a supervised machine learning algorithm that models the linear relationship between a continuous target variable ($y$, house `price`) and multiple input features ($X_1, X_2, \dots, X_n$) by fitting an optimal hyperplane using **Ordinary Least Squares (OLS)**:

$$\hat{y} = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_n X_n$$

- **Intercept ($\beta_0$):** Baseline predicted house price when all scaled and encoded features equal zero.
- **Coefficients ($\beta_i$):** Measure the change in predicted house price for a one-unit increase in feature $X_i$, holding all other features constant.
- **Objective:** Minimizes the sum of squared residuals $\sum (y_i - \hat{y}_i)^2$ between actual and predicted house prices.

---

## 1. Data Preprocessing & Train-Test Split
- **Categorical Encoding:**
  - Applied **Label Encoding** (`0`/`1` integers) to binary `yes`/`no` amenity features (`mainroad`, `guestroom`, `basement`, `prefarea`).
  - Applied **One-Hot Encoding** (`pd.get_dummies(..., drop_first=True, dtype=int)`) to `furnishingstatus`, creating `furnishingstatus_semi-furnished` and `furnishingstatus_unfurnished` relative to the baseline `furnished` category.
- **Feature Scaling:**
  - **Standardization (`StandardScaler`):** Applied to the skewed continuous feature `area` ($\mu = 0, \sigma = 1$).
  - **Normalization (`MinMaxScaler`):** Applied to bounded discrete integer features (`bedrooms`, `bathrooms`, `stories`, `parking`) to scale them into `[0, 1]`.
  - **Target (`price`):** Kept unscaled so error metrics and coefficients remain directly interpretable in actual currency units.
- **Train-Test Split:** Split the preprocessed dataset into **80% training** and **20% testing** sets (`random_state=42`).

---

## 2. Model Evaluation & Metrics
Evaluated the fitted `sklearn.linear_model.LinearRegression` model on the unseen test set:

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **MAE (Mean Absolute Error)** | `1,071,094.83` | On average, predicted house prices deviate from actual selling prices by **~1.07 million units**. |
| **MSE (Mean Squared Error)** | `2,022,654,039,310.18` | corresponds to an **RMSE of ~1,422,200.42**, showing larger residual errors on high-priced outlier homes. |
| **R² Score** | `0.5998` | The model explains **~60.0% of the variance** in house prices across the test set, providing a solid linear baseline while leaving ~40% to non-linear interactions and unmeasured location factors. |

---

## 3. Regression Line & Coefficient Interpretation
- **Regression Line (`Area` vs. `Price`):** Shows a clear upward-sloping red regression line, confirming that larger floor area consistently drives higher house prices, with wider prediction variance among high-area luxury properties.
- **Top Positive Drivers (`bathrooms`, `stories`, `parking`):** Among normalized `[0, 1]` discrete features, `bathrooms` (~`+3.4M` across its full range) and `stories` (~`+1.6M`) carry the largest positive weights, followed by `parking` (~`+0.8M`).
- **Location & Size (`prefarea`, `area`, `basement`, `bedrooms`, `mainroad`, `guestroom`):** Properties in a preferred area (`prefarea`, ~`+0.6M`), larger standardized `area` (~`+0.55M` per standard deviation), and homes with a `basement`, more `bedrooms`, `mainroad` access, or a `guestroom` all contribute positive price premiums.
- **Negative Furnishing Coefficients (`furnishingstatus_unfurnished`, `furnishingstatus_semi-furnished`):** Compared to fully `furnished` homes (the dropped baseline), `furnishingstatus_unfurnished` reduces predicted price by ~`-0.5M` and `furnishingstatus_semi-furnished` by ~`-0.2M`.
