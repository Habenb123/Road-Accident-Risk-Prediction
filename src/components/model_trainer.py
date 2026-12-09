import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score
from xgboost import XGBClassifier

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logger as logging


class ModelTrainer:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.calibrator_path = os.path.join("artifacts", "calibrator.pkl")
        self.metrics_path = os.path.join("artifacts", "training_metrics.json")

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        try:
            logging.info("Step 2: Defining candidate models (LogisticRegression, RandomForest, XGBoost)")
            candidates = {
                "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
                "RandomForest": RandomForestClassifier(
                    n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
                ),
                "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
            }

            logging.info("Step 3: 5-fold stratified CV (ROC-AUC) on 2021-2024 training data + 2025 temporal test evaluation")
            cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = {}
            benchmarks = []
            for name, model in candidates.items():
                fold_aucs = cross_val_score(
                    model, X_train, y_train, cv=cv_splitter, scoring="roc_auc", n_jobs=-1
                )
                cv_mean = float(fold_aucs.mean())
                cv_scores[name] = cv_mean

                model.fit(X_train, y_train)
                probs = model.predict_proba(X_test)[:, 1]
                t_roc = float(roc_auc_score(y_test, probs))
                t_pr = float(average_precision_score(y_test, probs))
                t_brier = float(brier_score_loss(y_test, probs))

                benchmarks.append({
                    "model": name,
                    "cv_auc_base": round(cv_mean, 4),
                    "cv_auc_tuned": None,
                    "test_auc": round(t_roc, 4),
                    "test_pr_auc": round(t_pr, 4),
                    "test_brier": round(t_brier, 4),
                    "selected": False,
                })
                logging.info(
                    f"{name}: CV ROC-AUC={cv_mean:.4f} | 2025 Test ROC-AUC={t_roc:.4f}, "
                    f"PR-AUC={t_pr:.4f}, Brier={t_brier:.4f}"
                )
                print(
                    f"{name:<20} CV AUC={cv_mean:.4f} | 2025 ROC-AUC={t_roc:.4f} | "
                    f"PR-AUC={t_pr:.4f} | Brier={t_brier:.4f}"
                )

            logging.info("Step 4: Tuning XGBoost (selected for accuracy, 250 KB footprint & native TreeSHAP)")
            best_name = "XGBoost"
            xgb_grid = {
                "max_depth": [4, 5, 6],
                "learning_rate": [0.03, 0.05, 0.1],
                "n_estimators": [150, 250],
            }
            search = GridSearchCV(
                XGBClassifier(eval_metric="logloss", subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1),
                xgb_grid,
                cv=cv_splitter,
                scoring="roc_auc",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            tuned_cv_auc = float(search.best_score_)

            print(f"\nBest model: {best_name} | Best params: {search.best_params_} | Tuned CV AUC: {tuned_cv_auc:.4f}")

            # Step 5 — Out-of-fold Isotonic Probability Calibration (zero leakage on 2025 test set)
            logging.info("Step 5: Fitting out-of-fold isotonic probability calibrator on 2021-2024 training data")
            oof_probs = cross_val_predict(
                best_model, X_train, y_train, cv=cv_splitter, method="predict_proba", n_jobs=-1
            )[:, 1]
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(oof_probs, y_train)

            # Evaluate raw vs calibrated on held-out 2025 temporal test set
            raw_test_probs = best_model.predict_proba(X_test)[:, 1]
            cal_test_probs = np.clip(calibrator.predict(raw_test_probs), 0.001, 0.999)

            test_roc_raw = float(roc_auc_score(y_test, raw_test_probs))
            test_roc_cal = float(roc_auc_score(y_test, cal_test_probs))
            test_pr_cal = float(average_precision_score(y_test, cal_test_probs))
            brier_raw = float(brier_score_loss(y_test, raw_test_probs))
            brier_cal = float(brier_score_loss(y_test, cal_test_probs))
            ksi_prevalence = float(np.mean(y_test))

            for b in benchmarks:
                if b["model"] == best_name:
                    b["cv_auc_tuned"] = round(tuned_cv_auc, 4)
                    b["test_auc"] = round(test_roc_cal, 4)
                    b["test_pr_auc"] = round(test_pr_cal, 4)
                    b["test_brier"] = round(brier_cal, 4)
                    b["selected"] = True

            report = classification_report(y_test, (cal_test_probs >= 0.5).astype(int), zero_division=0)
            print(
                f"2025 Temporal Test — ROC-AUC: {test_roc_cal:.4f} (raw {test_roc_raw:.4f}) | "
                f"PR-AUC: {test_pr_cal:.4f} (baseline {ksi_prevalence:.4f}) | "
                f"Brier: {brier_cal:.4f} (raw {brier_raw:.4f})"
            )
            print(report)

            # Step 6 — Save model, calibrator, and evaluation metrics
            os.makedirs("artifacts", exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump(best_model, f)
            with open(self.calibrator_path, "wb") as f:
                pickle.dump(calibrator, f)

            metrics_payload = {
                "split_strategy": "Temporal Split (Train: 2021-2024, Held-Out Test: 2025)",
                "spatial_features_excluded": True,
                "calibration_method": "5-Fold Out-of-Fold Isotonic Regression",
                "selected_model": f"{best_name} (Calibrated)",
                "hyperparameters": {
                    **search.best_params_,
                    "n_estimators": int(getattr(best_model, "n_estimators", None) or 100),
                },
                "train_records": int(len(y_train)),
                "test_records": int(len(y_test)),
                "test_ksi_prevalence": round(ksi_prevalence, 4),
                "test_roc_auc": round(test_roc_cal, 4),
                "test_pr_auc": round(test_pr_cal, 4),
                "test_brier_raw": round(brier_raw, 4),
                "test_brier_calibrated": round(brier_cal, 4),
                "benchmarks": benchmarks,
            }
            with open(self.metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics_payload, f, indent=2)

            logging.info(f"Saved model, calibrator, and metrics to artifacts/")
            return metrics_payload

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
        train_path, test_path
    )
    ModelTrainer().initiate_model_trainer(X_train, y_train, X_test, y_test)
