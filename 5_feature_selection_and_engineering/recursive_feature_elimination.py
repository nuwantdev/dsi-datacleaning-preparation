########################################################################################
# Recursive Feature Elimination with Corss Validation
# RFECV
########################################################################################

import pandas as pd
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

df = pd.read_csv("feature_selection_sample_data.csv")
print(df.sample(10))

X = df.drop(columns=["output"])
y = df[["output"]]
print(y.sample(10))

regressor = LinearRegression()
feature_selector = RFECV(regressor)

fit = feature_selector.fit(X, y)
optimal_feature_count = feature_selector.n_features_
print(f"Optimal number of features: {optimal_feature_count}")  # How many features

X_New = X.loc[:, feature_selector.get_support()]
print(X_New.columns)  # What are the feature names


plt.plot(
    range(1, len(fit.cv_results_["mean_test_score"]) + 1),
    fit.cv_results_["mean_test_score"],
    marker="o",
)
plt.title(
    f"Feature Selection using RFE \n Optimal number of features is {optimal_feature_count} (at score of {round(max(fit.cv_results_['mean_test_score']), 4)})"
)
plt.xlabel("#Of Features")
plt.ylabel("Model Score")
plt.tight_layout()
plt.show()
print()
