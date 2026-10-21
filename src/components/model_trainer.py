import os
import sys
from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix

from src.exception import CustomException
from src.logger import logger

# Try importing LightGBM or XGBoost if available, with graceful fallback
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


@dataclass
class ModelTrainerConfig:
    model_dir: str = "models"
    model_file_path: str = os.path.join(model_dir, "risk_model.joblib")
    preprocessor_file_path: str = os.path.join(model_dir, "preprocessor.joblib")


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()
        os.makedirs(self.config.model_dir, exist_ok=True)

    def prepare_data(self, data_path: str = "data/cleaned_collisions.csv"):
        """Loads data, removes target leakage/ID columns, and splits features/target."""
        try:
            logger.info(f"Loading dataset from {data_path} for training...")
            df = pd.read_csv(data_path)

            # 1. Target Formulation
            if "collision_severity" in df.columns:
                df["is_severe"] = df["collision_severity"].apply(lambda x: 1 if x in [1, 2] else 0)
            elif "severity_label" in df.columns:
                df["is_severe"] = df["severity_label"].apply(lambda x: 1 if x in ["Fatal", "Serious"] else 0)

            # 2. Leakage & Identifier columns to drop
            drop_columns = [
                "fatal_casualty_count", "serious_casualty_count", "total_casualties",
                "number_of_casualties", "has_pedestrian", "min_casualty_age", "max_casualty_age",
                "collision_injury_based", "enhanced_severity_collision",
                "collision_adjusted_severity_serious", "collision_adjusted_severity_slight",
                "did_police_officer_attend_scene_of_accident", "collision_index", "collision_ref_no",
                "collision_year", "year", "date", "time", "collision_datetime",
                "local_authority_district", "local_authority_ons_district",
                "local_authority_highway", "local_authority_highway_current",
                "lsoa_of_accident_location", "first_road_number", "second_road_number",
                "trunk_road_flag", "police_force", "collision_severity", "severity_label",
                "junction_detail_historic", "pedestrian_crossing_human_control_historic",
                "pedestrian_crossing_physical_facilities_historic", "carriageway_hazards_historic"
            ]

            df = df.drop(columns=[c for c in drop_columns if c in df.columns])
            df = df.dropna(subset=["latitude", "longitude"])

            # 3. Replace sentinels
            for col in df.select_dtypes(include=[np.number]).columns:
                if col != "is_severe":
                    df[col] = df[col].replace(-1, np.nan)

            X = df.drop(columns=["is_severe"])
            y = df["is_severe"]

            logger.info(f"Features prepared: {X.shape[1]} features, {X.shape[0]} samples. Target balance:\n{y.value_counts(normalize=True)}")
            return X, y

        except Exception as e:
            logger.error("Error during data preparation")
            raise CustomException(e, sys) from e

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """Constructs an sklearn ColumnTransformer for numeric and categorical pipelines."""
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        logger.info(f"Numeric features ({len(num_cols)}): {num_cols}")
        logger.info(f"Categorical features ({len(cat_cols)}): {cat_cols}")

        num_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        cat_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_pipeline, num_cols),
                ("cat", cat_pipeline, cat_cols)
            ]
        )
        return preprocessor

    def train_and_evaluate(self, data_path: str = "data/cleaned_collisions.csv"):
        """Full training and evaluation pipeline."""
        try:
            X, y = self.prepare_data(data_path)

            # Stratified train/test split to preserve severe accident ratio
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )

            logger.info(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

            # Fit Preprocessor
            preprocessor = self.build_preprocessor(X_train)
            X_train_trans = preprocessor.fit_transform(X_train)
            X_test_trans = preprocessor.transform(X_test)

            # Compute class imbalance weight
            neg_count, pos_count = np.bincount(y_train)
            scale_pos = neg_count / pos_count
            logger.info(f"Class imbalance scale_pos_weight: {scale_pos:.2f}")

            # Model Selection
            if HAS_LGBM:
                logger.info("Training LightGBM Classifier...")
                model = LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    max_depth=6,
                    scale_pos_weight=scale_pos,
                    random_state=42,
                    n_jobs=-1
                )
            else:
                logger.info("Training Random Forest Classifier...")
                model = RandomForestClassifier(
                    n_estimators=150,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )

            model.fit(X_train_trans, y_train)

            # Predictions & Evaluation
            y_pred = model.predict(X_test_trans)
            y_proba = model.predict_proba(X_test_trans)[:, 1]

            roc_auc = roc_auc_score(y_test, y_proba)
            pr_auc = average_precision_score(y_test, y_proba)
            report = classification_report(y_test, y_pred, target_names=["Slight", "Severe"])
            cm = confusion_matrix(y_test, y_pred)

            print("\n" + "="*50)
            print("MODEL EVALUATION RESULTS")
            print("="*50)
            print(f"ROC-AUC Score: {roc_auc:.4f}")
            print(f"PR-AUC Score:  {pr_auc:.4f}")
            print("\nConfusion Matrix:")
            print(cm)
            print("\nClassification Report:")
            print(report)

            # Save Artifacts
            joblib.dump(model, self.config.model_file_path)
            joblib.dump(preprocessor, self.config.preprocessor_file_path)
            logger.info(f"Model saved to {self.config.model_file_path}")
            logger.info(f"Preprocessor saved to {self.config.preprocessor_file_path}")

            return model, preprocessor

        except Exception as e:
            logger.error("Error during model training and evaluation")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_and_evaluate()
