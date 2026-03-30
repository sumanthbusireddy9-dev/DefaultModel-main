import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
except ImportError:
    tf = None


class DefaultModelPipeline:
    def __init__(
        self,
        model_path="xgb_model.pkl",
        scored_path="train_scored.csv",
        random_state=42,
        model_type="xgboost",
        epochs=20,
        batch_size=32,
    ):
        self.model_path = model_path
        self.scored_path = scored_path
        self.random_state = random_state
        self.model_type = model_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.mu = None
        self.sd = None

    def load_data(self, csv_path="train.csv"):
        df = pd.read_csv(csv_path)
        if "target" not in df.columns:
            raise ValueError("Input CSV must contain 'target' column")

        y = df["target"].astype(int)
        X = df.drop(columns=["target", "id"], errors="ignore")
        return X, y, df

    def preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # missing imputation
        X[["utl", "open_trd", "inc_mon"]] = X[["utl", "open_trd", "inc_mon"]].fillna(0)
        X[["book_mon", "age", "pd_day"]] = X[["book_mon", "age", "pd_day"]].fillna(999)

        # type conversion
        X = X.astype(float)

        # business rule
        mask = X["book_mon"] > 20
        X.loc[mask, "utl"] = X.loc[mask, "utl"] * 1.5
        X.loc[~mask, "utl"] = X.loc[~mask, "utl"] * 2

        # normalization
        self.mu = X.mean()
        self.sd = X.std().replace(0, 1)
        X = (X - self.mu) / self.sd

        # Check for NaN/inf
        if X.isnull().any().any() or np.isinf(X.values).any():
            print("Warning: NaN or inf detected in preprocessed data")
            X = X.fillna(0).replace([np.inf, -np.inf], 0)

        return X

    def split(self, X: pd.DataFrame, y: pd.Series, test_size=0.2):
        return train_test_split(X, y, test_size=test_size, random_state=self.random_state)

    def build_tf_model(self, input_dim: int):
        if tf is None:
            raise ImportError("TensorFlow is not installed. Install tensorflow to use model_type='tensorflow'.")

        model = Sequential(
            [
                Dense(32, activation="relu", input_shape=(input_dim,)),
                Dropout(0.1),
                Dense(16, activation="relu"),
                Dense(1, activation="sigmoid"),
            ]
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["AUC"])
        return model

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        if self.model_type == "xgboost":
            self.model = XGBClassifier(
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                n_estimators=250,
                objective="binary:logistic",
                eval_metric="auc",
                use_label_encoder=False,
                random_state=self.random_state,
            )
            self.model.fit(X_train, y_train)

        elif self.model_type == "tensorflow":
            self.model = self.build_tf_model(X_train.shape[1])
            # Convert to numpy arrays
            X_train_np = X_train.values.astype(np.float32)
            y_train_np = y_train.values.astype(np.float32)
            self.model.fit(
                X_train_np,
                y_train_np,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.1,
                verbose=0,
            )

        else:
            raise ValueError("Unsupported model_type. Choose 'xgboost' or 'tensorflow'.")

        return self.model

    def evaluate(self, X: pd.DataFrame, y: pd.Series, stage=""):
        if self.model is None:
            raise RuntimeError("Model is not trained yet")

        if self.model_type == "xgboost":
            probs = self.model.predict_proba(X)[:, 1]
        else:
            X_np = X.values.astype(np.float32)
            probs = self.model.predict(X_np).ravel()
            if np.any(np.isnan(probs)):
                print(f"Warning: NaN detected in {stage} predictions. Model may not have trained properly.")
                probs = np.nan_to_num(probs, nan=0.5)  # fallback to 0.5

        auc = roc_auc_score(y, probs)
        print(f"{stage}_auc: {auc:.6f}")
        return auc

    def save_model(self):
        if self.model is None:
            raise RuntimeError("No model to save")

        if self.model_type == "xgboost":
            with open(self.model_path, "wb") as f:
                pickle.dump(self.model, f)

        elif self.model_type == "tensorflow":
            if self.model_path.endswith(".pkl"):
                raise ValueError("For TensorFlow model, use a .h5 or folder path instead of .pkl")
            self.model.save(self.model_path)

        print(f"Model saved to {self.model_path}")

    def save_scored(self, df: pd.DataFrame, X: pd.DataFrame):
        if self.model is None:
            raise RuntimeError("No model available for scoring")

        df = df.copy()
        if self.model_type == "xgboost":
            probs = self.model.predict_proba(X)[:, 1]
        else:
            X_np = X.values.astype(np.float32)
            probs = self.model.predict(X_np).ravel()
            probs = np.nan_to_num(probs, nan=0.5)  # handle NaN

        df["score"] = (700 - 400 * probs).round().astype(int)
        df.to_csv(self.scored_path, index=False)
        print(f"Scored file saved to {self.scored_path}")

    def fit_and_score(self, csv_path="train.csv", test_size=0.2):
        X, y, df = self.load_data(csv_path)
        X_proc = self.preprocess(X)
        X_train, X_valid, y_train, y_valid = self.split(X_proc, y, test_size)
        self.train(X_train, y_train)
        self.evaluate(X_train, y_train, stage="train")
        self.evaluate(X_valid, y_valid, stage="valid")
        self.save_model()
        self.save_scored(df, X_proc)


def run_pipeline(
    csv_path="train.csv",
    model_path="xgb_model.pkl",
    scored_path="train_scored.csv",
    model_type="xgboost",
    test_size=0.2,
    random_state=42,
    epochs=20,
    batch_size=32,
    xgb_params=None,
):
    pipeline = DefaultModelPipeline(
        model_path=model_path,
        scored_path=scored_path,
        random_state=random_state,
        model_type=model_type,
        epochs=epochs,
        batch_size=batch_size,
    )

    if model_type == "xgboost" and xgb_params is not None:
        pipeline.xgb_params = xgb_params

    pipeline.fit_and_score(csv_path=csv_path, test_size=test_size)
    return pipeline


def sweep_xgboost(
    csv_path="train.csv",
    scored_path="train_scored.csv",
    test_size=0.2,
    random_state=42,
):
    best = None
    best_auc = 0.0

    grid = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 150},
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.02, "n_estimators": 300},
    ]

    for params in grid:
        print("\n--- XGBoost params:", params)
        pipeline = DefaultModelPipeline(
            model_path="xgb_model.pkl",
            scored_path=scored_path,
            random_state=random_state,
            model_type="xgboost",
        )
        pipeline.xgb_params = params

        # monkey patch the params into train
        orig_train = pipeline.train

        def train_with_params(X_train, y_train):
            pipeline.model = XGBClassifier(
                max_depth=params["max_depth"],
                learning_rate=params["learning_rate"],
                subsample=0.9,
                colsample_bytree=0.9,
                n_estimators=params["n_estimators"],
                objective="binary:logistic",
                eval_metric="auc",
                use_label_encoder=False,
                random_state=pipeline.random_state,
            )
            pipeline.model.fit(X_train, y_train)
            return pipeline.model

        pipeline.train = train_with_params
        pipeline.fit_and_score(csv_path=csv_path, test_size=test_size)

        # evaluate on validation to pick best
        X, y, _ = pipeline.load_data(csv_path)
        X_proc = pipeline.preprocess(X)
        _, X_valid, _, y_valid = pipeline.split(X_proc, y, test_size=test_size)
        auc = pipeline.evaluate(X_valid, y_valid, stage="sweep_eval")

        if auc > best_auc:
            best_auc = auc
            best = params

    print(f"\nBest params: {best} with valid_auc={best_auc:.6f}")
    return best, best_auc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train and score default model")
    parser.add_argument("--data", default="train.csv", help="Input CSV path")
    parser.add_argument("--model", default="xgb_model.pkl", help="Output model path")
    parser.add_argument("--score", default="train_scored.csv", help="Output scored CSV path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--model-type", choices=["xgboost", "tensorflow"], default="xgboost", help="Model engine")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs for tensorflow")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for tensorflow")
    parser.add_argument("--sweep", action="store_true", help="Run XGBoost hyperparameter sweep")
    args = parser.parse_args()

    if args.sweep:
        sweep_xgboost(csv_path=args.data, scored_path=args.score, test_size=args.test_size, random_state=args.random_state)
    else:
        run_pipeline(
            csv_path=args.data,
            model_path=args.model,
            scored_path=args.score,
            model_type=args.model_type,
            test_size=args.test_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )