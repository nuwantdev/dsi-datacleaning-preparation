####################################################################################################
# MISSING VALUES HANDLING WITH SIMPLEIMPUTER
#
# ONLY use the imputing to the Training data. Not for test data
####################################################################################################

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


my_df = pd.DataFrame(
    {
        "A": [1, 4, 7, 10, 13],
        "B": [3, 6, 9, np.nan, 15],
        "C": [2, 5, np.nan, 11, np.nan],
    }
)

print(my_df)

# In Scikit lingos, 'fit' is mean by learning and 'transform' mean by do the calculation

# Create the SimpleImputer object
simple_imputer = SimpleImputer()

# Learn the dataframe
simple_imputer.fit(my_df)
# Apply and do the calculation
# print(simple_imputer.transform(my_df))

# Create new DataFrame and assign the values
my_df1 = simple_imputer.transform(my_df)
print(my_df1)

# SIMPLE-WAY TO DO THE FIT & TRANSFORM
my_df2 = simple_imputer.fit_transform(my_df)
print(my_df2)


# Assign imputed values to a DataFrame
my_df4 = pd.DataFrame(data=simple_imputer.fit_transform(my_df), columns=my_df.columns)
print(my_df4)

# Impute Selected Columns
my_df['B'] = simple_imputer.fit_transform(my_df[['B']])
print(my_df)