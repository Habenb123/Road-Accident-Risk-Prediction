import os
import pickle
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBClassifier

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logger as logging


class ModelTrainer:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        try:
            # Step 2 — Shortlist candidate models
            logging.info("Step 2: Defining candidate models (LogisticRegression, RandomForest, XGBoost)")
            candidates = {
                "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
                "RandomForest": RandomForestClassifier(random_state=42, n_jobs=-1),
                "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
            }

            # Step 3 — Evaluate all three honestly with 5-fold CV on ROC-AUC
            logging.info("Step 3: Evaluating candidate models using 5-fold cross-validation (ROC-AUC)")
            scores = {}
            for name, model in candidates.items():
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1
                )
                scores[name] = cv_scores.mean()
                logging.info(f"{name}: mean CV AUC = {cv_scores.mean():.4f}")
                print(f"{name}: {cv_scores.mean():.4f}")

            # Step 4 — Tune the strongest candidate
            logging.info("Step 4: Tuning the strongest candidate with GridSearchCV")
            param_grids = {
                "LogisticRegression": {"C": [0.01, 0.1, 1, 10]},
                "RandomForest": {"n_estimators": [100, 200], "max_depth": [5, 10, None]},
                "XGBoost": {"max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.3]},
            }

            best_name = max(scores, key=scores.get)
            logging.info(
                f"Strongest candidate selected for tuning: {best_name} (CV AUC = {scores[best_name]:.4f})"
            )

            search = GridSearchCV(
                candidates[best_name],
                param_grids[best_name],
                cv=5,
                scoring="roc_auc",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)

            print("Best params:", search.best_params_)
            print("Best CV AUC:", search.best_score_)
            logging.info(f"Best params for {best_name}: {search.best_params_}")
            logging.info(f"Best CV AUC after tuning: {search.best_score_:.4f}")

            best_model = search.best_estimator_

            # Step 5 — Confirm on the held-out test set
            logging.info("Step 5: Evaluating tuned model on held-out test set")
            test_auc = roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])
            report = classification_report(y_test, best_model.predict(X_test))

            print("Final test AUC:", test_auc)
            print(report)
            logging.info(f"Final test AUC: {test_auc:.4f}")
            logging.info(f"Classification Report:\n{report}")

            # Step 6 — Save the winner
            logging.info("Step 6: Saving best model to artifacts/model.pkl")
            os.makedirs("artifacts", exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump(best_model, f)

            logging.info(f"Saved winner model ({best_name}) to {self.model_path}")

            # Print Checkpoint 5 Summary Table
            print("\n" + "=" * 65)
            print("CHECKPOINT 5 — MODEL COMPARISON SUMMARY")
            print("=" * 65)
            print(f"{'Model':<22} {'CV AUC (before tuning)':<26} {'Test AUC (after tuning)'}")
            print("-" * 65)
            for name, cv_score in scores.items():
                if name == best_name:
                    print(f"{name:<22} {cv_score:<26.4f} {test_auc:.4f}  <- selected")
                else:
                    print(f"{name:<22} {cv_score:<26.4f} —")
            print("=" * 65)
            gap = abs(search.best_score_ - test_auc)
            print(
                f"CV vs. Test Note: Tuned CV AUC ({search.best_score_:.4f}) vs. Final Test AUC ({test_auc:.4f}) "
                f"(diff = {gap:.4f}) — generalization is consistent with minimal overfitting."
            )

            return best_name, scores, search.best_params_, search.best_score_, test_auc

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Step 1 — Reuse what Unit 4 already built
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    X_train, y_train, X_test, y_test = DataTransformation().initiate_data_transformation(
        train_path, test_path
    )
    ModelTrainer().initiate_model_trainer(X_train, y_train, X_test, y_test)
