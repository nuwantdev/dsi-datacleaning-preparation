import pandas as pd
import matplotlib.pyplot as plt

my_df = pd.DataFrame(
    {
        "name": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "input1": [15, 41, 44, 47, 50, 53, 56, 59, 99],
        "input2": [29, 41, 44, 47, 50, 53, 56, 59, 66],
    }
)
numerical_columns = ["input1", "input2"]


my_df.plot(kind="box", vert=False)
plt.show()

# IQR Method
for col in numerical_columns:
    q1 = my_df[col].quantile(0.25)
    q3 = my_df[col].quantile(0.75)
    _, mean, std, *_ = my_df[[col]].describe().iterrows()
    iqr = q3 - q1
    min_border = q1 - 1.5 * iqr
    max_border = q3 + 1.5 * iqr
    outlier_condition = (my_df[col] < min_border) | (my_df[col] > max_border)
    outliers = my_df[outlier_condition].index

    len_outliers = len(outliers)

    print(f"{len_outliers} detected in column {col}")
    if len_outliers > 0:
        my_df[col] = my_df[col].drop(outliers)

my_df.plot(kind="box", vert=False)
plt.show()

print(my_df.describe())

# Using Standard Deviation
my_df = pd.DataFrame(
    {
        "name": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "input1": [15, 41, 44, 47, 50, 53, 56, 59, 99],
        "input2": [29, 41, 44, 47, 50, 53, 56, 59, 66],
    }
)

my_df.plot(kind="box", vert=False)
plt.title("Removing Outliers Using Std")

for col in numerical_columns:
    mean = my_df[col].mean()
    std = my_df[col].std()
    min_border = mean - std * 3
    max_border = mean + std * 3

    outlier_condition = (my_df[col] < min_border) | (my_df[col] > max_border)
    outliers = my_df[outlier_condition].index

    len_outliers = len(outliers)

    print(f"{len_outliers} detected in column {col}")
    if len_outliers > 0:
        my_df[col] = my_df[col].drop(outliers)

plt.show()
