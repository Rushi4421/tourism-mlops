import os
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_DIR = "tourism_project/data"
RAW_FILE = os.path.join(DATA_DIR, "tourism.csv")

TARGET = "ProdTaken"

# Only information available before contacting the customer.
FEATURES = [
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
]

def main():
    print("Loading raw tourism dataset...")
    df = pd.read_csv(RAW_FILE)
    print("Original shape:", df.shape)

    # Remove index and identifier columns.
    df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

    # Clean text fields.
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].str.strip()

    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # Remove duplicate records.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplicates removed:", before - len(df))

    # Validate required columns.
    required = FEATURES + [TARGET]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[required].copy()

    # Separate features and target.
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # Stratified split.
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Save local datasets.
    outputs = {
        "Xtrain.csv": Xtrain,
        "Xtest.csv": Xtest,
        "ytrain.csv": ytrain.to_frame(name=TARGET),
        "ytest.csv": ytest.to_frame(name=TARGET),
    }

    for filename, data in outputs.items():
        path = os.path.join(DATA_DIR, filename)
        data.to_csv(path, index=False)
        print(f"Saved {path}: {data.shape}")

    print("\nData preparation completed.")
    print("Training shape:", Xtrain.shape)
    print("Testing shape:", Xtest.shape)
    print("Training purchase rate:", round(ytrain.mean(), 4))
    print("Testing purchase rate:", round(ytest.mean(), 4))
    print("Features used:", len(FEATURES))
    print("Excluded pitch-stage fields:")
    print("DurationOfPitch, NumberOfFollowups, ProductPitched, PitchSatisfactionScore")

if __name__ == "__main__":
    main()
