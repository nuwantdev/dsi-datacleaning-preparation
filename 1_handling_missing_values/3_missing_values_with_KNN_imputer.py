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

print(my_df)

# k=5
knn_imputer = KNNImputer()  # weights = 'uniform', n_neighbors = 5
my_df1 = pd.DataFrame(data=knn_imputer.fit_transform(my_df), columns=my_df.columns)
print(my_df1)


# k=2
knn_imputer = KNNImputer(n_neighbors=2)  # weights = 'uniform'
my_df1 = pd.DataFrame(data=knn_imputer.fit_transform(my_df), columns=my_df.columns)
print(my_df1)

# Here 'weights' means, a numerical value given by the algorithm itself, it is not visible to outside. 
# This weight helps to determine the output
# 'uniform' means every data point is having a same weight
# 'distance' means close data points to the target have more weight than a distance data point
# Normally, weight = 'distance' gives the proper output

# k = 2 & weight = 'distance'
knn_imputer = KNNImputer(n_neighbors=2, weights='distance')  # weights = 'uniform'
my_df1 = pd.DataFrame(data=knn_imputer.fit_transform(my_df), columns=my_df.columns)
print(my_df1)