####################################################################################################
# MISSING VALUES HANDLING WITH KNNIMPUTER
#
# ONLY use the imputing to the Training data. Not for test data
####################################################################################################

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

my_df = pd.DataFrame(
    {"A": [1, 2, 3, 4, 5], "B": [1, 1, 3, 3, 4], "C": [1, 2, 9, np.nan, 20]}
)
forcely_removed_value = 1
# print(my_df)
my_df.loc[0, "A"] = np.nan
print()
# print(my_df)

k = [1, 2, 3, 4, 5]
k_errors = []
for k_value in k:
    knn_imputer = KNNImputer(n_neighbors=k_value, weights="distance")
    knn_imputer_temp = knn_imputer.fit_transform(my_df)
    temp_value = knn_imputer_temp[0, 0]
    print()
    error_ = abs(temp_value - forcely_removed_value)
    k_errors.append((k_value, error_))
print(k_errors)


knn_imputer = KNNImputer(n_neighbors=1, weights="distance")
my_df1 = pd.DataFrame(data=knn_imputer.fit_transform(my_df), columns=my_df.columns)
print()
print(my_df1)
