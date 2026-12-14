# Data Cleaning & Preparation Checklist
1. Missing Values
    - **SimpleImputer** from scikit-learn enables the static imputation of missing values, using either
      a **constant value** or a column **mean, median or even the most common value (mode)**
    - **KNNImputer** from the scikit-learn library using the k-nearest-neighbours algorithm to **dynamically** impute
      missing numerical values by utilising other data-points that **appear similar** across other available numerical features.

      It makes the assumption that other similar looking data points will give a *better estimation* of what the missing value is likely to be.

2. Duplicate Data & Low Varation Data
3. Incorrect Data or Irrelevant Data
4. Categorical Variables
5. Outliers
6. Feature Scaling
7. Feature Engineering & Feature Selection
8. Validation Split
