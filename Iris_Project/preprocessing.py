import pandas as pd

# Load dataset
df = pd.read_csv("iris-data.csv")

# First 5 rows
print(df.head())

# Shape
print("Shape:", df.shape)

# Data types
print("\nData Types:\n", df.dtypes)

# Missing values
print("\nMissing Values:\n", df.isnull().sum())

# Statistical summary
print("\nSummary:\n", df.describe())


# Fill missing values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Check again
print("\nMissing Values After Filling:\n", df.isnull().sum())


import seaborn as sns
import matplotlib.pyplot as plt

# Boxplot
df.plot(kind='box', subplots=True, layout=(2,2), figsize=(10,8))
plt.show()

#IQR Method 
# Select column
col = 'sepal_width_cm'

Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df[col] < lower) | (df[col] > upper)]

print("Outliers count:", len(outliers))

for col in df.select_dtypes(include=['float64', 'int64']).columns:
    lower = df[col].quantile(0.01)
    upper = df[col].quantile(0.99)
    
    df[col] = df[col].clip(lower, upper)

    df.plot(kind='box', subplots=True, layout=(2,2), figsize=(10,8))
plt.show()


for col in df.select_dtypes(include=['float64', 'int64']).columns:
    lower = df[col].quantile(0.01)
    upper = df[col].quantile(0.99)
    df[col] = df[col].clip(lower, upper)

print("Outliers handled!")


from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

num_cols = df.select_dtypes(include=['float64', 'int64']).columns
df[num_cols] = scaler.fit_transform(df[num_cols])

print("Data normalized!")


df['class'] = df['class'].astype('category').cat.codes

print("Encoded data:\n", df.head())



df.to_csv("processed_iris.csv", index=False)

print("File saved successfully!")


import matplotlib.pyplot as plt

df.hist(figsize=(10, 8))
plt.show()