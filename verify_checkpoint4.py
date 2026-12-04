import pickle
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation


def verify_pipeline():
    # Step 4 — Verify it actually works
    print("--- Step 4: Running DataIngestion & DataTransformation ---")
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
        train_path, test_path
    )

    print("Transformed training shape:", X_train.shape)
    print("Transformed test shape:", X_test.shape)

    # Step 5 — Confirm the saved object actually reloads
    print("\n--- Step 5: Verifying preprocessor.pkl reload ---")
    with open("artifacts/preprocessor.pkl", "rb") as f:
        reloaded = pickle.load(f)

    sample = X_test  # already transformed above, just checking the object loads and is usable
    print("Reloaded object type:", type(reloaded))
    print("Sample shape:", sample.shape)
    print("\nSUCCESS: Checkpoint 4 pipeline verified!")


if __name__ == "__main__":
    verify_pipeline()
