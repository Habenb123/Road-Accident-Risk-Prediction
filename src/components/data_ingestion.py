import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logger as logging
from src.exception import CustomException


class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "raw.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self):
        try:
            logging.info("Starting STATS19 data ingestion")
            df = pd.read_csv("data/cleaned_collisions.csv")

            # Fix the STATS19 quirks right here at the source:
            # 1. Create the binary target column 'is_severe' (1 = Fatal/Serious, 0 = Slight)
            if "collision_severity" in df.columns:
                df["is_severe"] = df["collision_severity"].apply(
                    lambda x: 1 if x in [1, 2] else 0
                )
            elif "severity_label" in df.columns:
                df["is_severe"] = df["severity_label"].apply(
                    lambda x: 1 if x in ["Fatal", "Serious"] else 0
                )

            # 2. Drop target leakage columns (post-collision casualty outcomes) and raw severity labels
            leakage_cols = [
                "collision_severity",
                "severity_label",
                "fatal_casualty_count",
                "serious_casualty_count",
                "total_casualties",
                "number_of_casualties",
                "has_pedestrian",
                "min_casualty_age",
                "max_casualty_age",
                "collision_injury_based",
                "enhanced_severity_collision",
                "collision_adjusted_severity_serious",
                "collision_adjusted_severity_slight",
                "did_police_officer_attend_scene_of_accident",
                "junction_detail_historic",
                "pedestrian_crossing_human_control_historic",
                "pedestrian_crossing_physical_facilities_historic",
                "carriageway_hazards_historic",
            ]
            df = df.drop(columns=[c for c in leakage_cols if c in df.columns])

            # 3. Drop rows without valid coordinates
            df = df.dropna(subset=["latitude", "longitude"])

            # 4. Replace STATS19 -1 sentinel values with NaN across numeric features
            for col in df.select_dtypes(include=[np.number]).columns:
                if col != "is_severe":
                    df[col] = df[col].replace(-1, np.nan)

            os.makedirs(os.path.dirname(self.raw_data_path), exist_ok=True)
            df.to_csv(self.raw_data_path, index=False, header=True)

            logging.info("Applying temporal split: Train (2021-2024) vs. Future Holdout Test (2025)")
            if "year" in df.columns and (df["year"] == 2025).any():
                train_set = df[df["year"] <= 2024].copy()
                test_set = df[df["year"] == 2025].copy()
            else:
                train_set, test_set = train_test_split(
                    df, test_size=0.2, random_state=42, stratify=df["is_severe"]
                )

            logging.info(
                f"Temporal split sizes — Train (2021-2024): {len(train_set):,}, "
                f"Test (2025): {len(test_set):,}"
            )

            train_set.to_csv(self.train_data_path, index=False, header=True)
            test_set.to_csv(self.test_data_path, index=False, header=True)

            logging.info("Data ingestion completed")
            return self.train_data_path, self.test_data_path

        except Exception as e:
            raise CustomException(e, sys)
