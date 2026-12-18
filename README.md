# Data Cleaning & Preparation Checklist
## 1. Missing Values
    You can **drop the missing data** completely or follow a suitable ***imputation approach***.

    You can use Pandas or scilit-learn imputation approches. scikit-learn approach is more clean because data cleaning logic 
    is with the single phase in ML the pipeline. However can do with both Pandas and scikit-learn

    ***scikit-learn Imputation methods***
    - **SimpleImputer** from scikit-learn enables the static imputation of missing values, using either
      a **constant value** or a column **mean, median or even the most common value (mode)**
    - **KNNImputer** from the scikit-learn library using the k-nearest-neighbours algorithm to **dynamically** impute
      missing numerical values by utilising other data-points that **appear similar** across other available numerical features.

      It makes the assumption that other similar looking data points will give a *better estimation* of what the missing value is likely to be.

2. Duplicate Data & Low Varation Data
3. Incorrect Data or Irrelevant Data
4. Categorical Variables
   Use One-Hot Encoding to handle the categorical features.

   - The **Dummy Variable Trap** is where input variables perfectly predict each other - **Creating multicollinearity**
     So, Solution to the Dummy Variable Trap is removing one column of the generated one hot encoded classes
     Eg: If you created 5 dummy vaiable columns, Remove 1
5. Outliers
   **Outlier** can be any value that differs **significantly** from other values
   
   We can detect and remove outliers as following methods,
   1. Using percentiles
   2. Using std
   3. z-score
   4. modified z-score

6. Feature Scaling
Feature scaling is where we force the values from different columns to exist on the same scale, in order to enhance the learning capabilities of the model.

The two most common techniques are **Standardization** and **Normalization**
- **Standardization**: Rescales data to have a mean of 0 and standard deviation of 1
- **Normalization**: Rescales data so that it exists in a range between 0 and 1

7. Feature Engineering & Feature Selection
**Feature Selection** is the process used to select the **input variables** that are **most important** to your Machine Learning task.
**Why use feature selection**
- Lower Compitational Cost
- Easier to Understand & Explain
- Improved Model Accuracy
**Methods**
- Correlation Matrix
- Univariate Feature: Selection (Applying statistical tests to find relationships between the output variable. and each input variable in isolation)
- Recursive Feature Elimination (RFE): Fits a model that starts with **all** input variables, then **iteratively removes** those with the **weakest relationship** with the output until the desired number of features is reached. -> RFECV (Recursive Feature Elimination with Corss Validation)
8. Validation Split
