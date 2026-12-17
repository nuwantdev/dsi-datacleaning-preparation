import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler


df = pd.DataFrame(
    {"Height": [1.98, 1.77, 1.76, 1.80, 1.64], "Weight": [99, 81, 70, 86, 82]}
)

print(df)

plt.subplot(2, 2, 1)
plt.title("Unscaler")
plt.scatter(df["Weight"], df["Height"])
plt.xlabel("Weight")
plt.ylabel("Height")


# Standardization
standard_scaler = StandardScaler()
df1 = pd.DataFrame(data=standard_scaler.fit_transform(df), columns=df.columns)
plt.subplot(2, 2, 3)
plt.scatter(df1["Weight"], df1["Height"], color="orange")
plt.title("Standardisation")
plt.xlabel("Weight")
plt.ylabel("Height")
print(df1)

# Normalization (min-max scaler)
minmax_scaler = MinMaxScaler()
plt.subplot(2, 2, 4)
df2 = pd.DataFrame(data=minmax_scaler.fit_transform(df), columns=df.columns)
plt.scatter(df2["Weight"], df2["Height"], color="green")
plt.title("Min-Max Scaler")
plt.xlabel("Weight")
plt.ylabel("Height")

plt.tight_layout()
plt.show()
