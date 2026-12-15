####################################################################################################
# DEALING WITH CATEGORICAL VALUES - ONE HOT ENCODING
####################################################################################################

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


my_df = pd.DataFrame(
    {
        "input1": [1, 2, 3, 4, 5],
        "input2": ["A", "A", "B", "B", "C"],
        "input3": ["X", "X", "X", "Y", "Y"],
    }
)

categorical_vars = ["input2", "input3"]

print(my_df)

one_hot_encoder = OneHotEncoder(sparse_output=False, drop="first")


encoder_vars_array = one_hot_encoder.fit_transform(my_df[categorical_vars])
encoder_feature_names = one_hot_encoder.get_feature_names_out(categorical_vars)
encoder_vars_df = pd.DataFrame(data=encoder_vars_array, columns=encoder_feature_names)

print()
print(encoder_vars_df)

my_df_new = pd.concat(
    [my_df.reset_index(drop=True), encoder_vars_df.reset_index(drop=True)], axis=1
)
my_df_new.drop(categorical_vars, axis=1, inplace=True)
print()
print(my_df_new)
