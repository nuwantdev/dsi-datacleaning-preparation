########################################################################################
# Univariate Feature Selection - Regression Template
########################################################################################

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression

df = pd.read_csv("feature_selection_sample_data.csv")
print(df.sample(10))

# Seperate inputs (features) variables and output variable

X = df.drop(columns=["output"])
print()
print(X.head())

y = df["output"]
print()
print(y.head())

feature_selector = SelectKBest(f_regression, k="all")
fit = feature_selector.fit(X, y)

p_values_df = pd.DataFrame(data=fit.pvalues_)
f_scores_df = pd.DataFrame(data=fit.scores_)
input_df = pd.DataFrame(data=X.columns)

print(p_values_df)
print(f_scores_df)
print(input_df)

summary_df = pd.concat([input_df, p_values_df, f_scores_df], axis=1)
summary_df.columns = ["input_variable", "p_value", "f_score"]
print(summary_df)

summary_df.sort_values(by="p_value", inplace=True)
print()
print(summary_df)

p_value_threshold = 0.05
f_score_threshold = 5

condition = (summary_df["p_value"] <= p_value_threshold) | (
    summary_df["f_score"] >= f_score_threshold
)
selected_variables = summary_df[condition]

print()
print(selected_variables)

selected_variables_columns = selected_variables["input_variable"].to_list()
print()
print(selected_variables_columns)

print(X)
X_New = X.loc[:, selected_variables_columns]
print(X_New)
