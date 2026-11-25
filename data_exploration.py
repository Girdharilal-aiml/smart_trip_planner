
import pandas as pd

# Load datasets
attractions = pd.read_csv("data/raw/tourism_with_id.csv")
ratings = pd.read_csv("data/raw/tourism_rating.csv")
users = pd.read_csv("data/raw/user.csv")
packages = pd.read_csv("data/raw/package_tourism.csv")

# Display dataset information
print("ATTRACTIONS DATASET")
print(attractions.shape)
print(attractions.columns.tolist())
print(attractions.head())

print("\nRATINGS DATASET")
print(ratings.shape)
print(ratings.columns.tolist())
print(ratings.head())

print("\nUSERS DATASET")
print(users.shape)
print(users.columns.tolist())

print("\nPACKAGES DATASET")
print(packages.shape)
print(packages.columns.tolist())
