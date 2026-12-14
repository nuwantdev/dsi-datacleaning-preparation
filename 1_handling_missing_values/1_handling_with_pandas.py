####################################################################################################
# MISSING VALUES HANDLING WITH PANDAS
####################################################################################################

import pandas as pd
import numpy as np

my_df = pd.DataFrame(
    {"A": [1, 2, 4, np.nan, 5, np.nan, 7], "B": [4, np.nan, 7, np.nan, 1, np.nan, 2]}
)

print(my_df)
print()

# DROPING MISSING VALUES

# Finding the missing values
print(my_df.isna())
print()
print(my_df.isna().sum())
sum = my_df.isna().sum()
print("Propotion of the missing values: ", (sum["A"] + sum["B"]) / my_df.shape[0] * 100)
print(
    "If the missing percentage is very small, then better to remove them. If not, we have to go for an imputation approach"
)

# Droping missing values
my_df.dropna()  # default is any
# my_df.dropna(how='any', inplace=True)

print()
print(my_df.isna().sum())
print(my_df)

# my_df.dropna(how='all', inplace=True)
print()
print(my_df.isna().sum())
print(my_df)

# removing column-wise
print(my_df)
# my_df.dropna(how='any', subset=['B'], inplace=True)
print(my_df)


# FILLING MISSING VALUES
print()
print(my_df)
# my_df.fillna(value=100, inplace=True)
print(my_df)

# Filling with the column mean
mean_col_a = my_df["A"].mean()
# my_df['A'] = my_df['A'].fillna(value=mean_col_a)
print(my_df)

# Replace with each column mean in an easy way
my_df.fillna(value=my_df.mean(), inplace=True)
print(my_df)
