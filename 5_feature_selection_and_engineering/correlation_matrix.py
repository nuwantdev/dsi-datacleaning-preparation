import pandas as pd

df = pd.read_csv("feature_selection_sample_data.csv")
correlation_matrix = df.corr()

print(correlation_matrix)

"""
          output    input1    input2    input3    input4
output  1.000000  0.789747  0.795518 -0.128295  0.086331
input1  0.789747  1.000000  0.610206 -0.140955  0.074541
input2  0.795518  0.610206  1.000000 -0.128990  0.121853
input3 -0.128295 -0.140955 -0.128990  1.000000 -0.020888
input4  0.086331  0.074541  0.121853 -0.020888  1.000000


input1 and input2 have a strong positive correlation with output

But,
input1 & input2 also have s strong positive correlation. This is called 'Multicolinearity"

This type of correlation among features tends to give poor model predictions. Linear Regression models 
have this effect.

This is a good example of the limitation of the correlation matrix approach

"""
