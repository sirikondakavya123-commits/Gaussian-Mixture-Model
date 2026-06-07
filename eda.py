import pandas as pd

df = pd.read_csv("data/marketing_campaign.csv", sep="\t")

print("Shape:", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicates")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df.to_csv(
    "data/cleaned_customers.csv",
    index=False
)

print("Cleaned dataset saved")