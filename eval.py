import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# ==============================
# 설정
# ==============================
DATA_PATH = "results/all_fault_errors.csv"
RANDOM_STATE = 31


# ==============================
# Feature 생성
# ==============================
def build_rf_features(df):
    feats = (
        df.groupby(["condition", "video", "id"])
          .agg(
              err_mean=("error", "mean"),
              err_std=("error", "std"),
              err_max=("error", "max"),
              err_rms=("error", lambda x: np.sqrt(np.mean(x**2))),
              err_p95=("error", lambda x: np.percentile(x, 95)),
          )
          .reset_index()
    )

    X = feats.pivot_table(
        index=["condition", "video"],
        columns="id",
        values=["err_mean", "err_std", "err_max", "err_rms", "err_p95"]
    )

    X.columns = [f"id{j}_{k}" for k, j in X.columns]
    return X.reset_index()


# ==============================
# 메인
# ==============================
def main():
    # ---------- 데이터 로드 ----------
    df = pd.read_csv(DATA_PATH)
    assert {"condition", "video", "id", "error"}.issubset(df.columns)

    # ---------- Feature / Label ----------
    X = build_rf_features(df)

    y = (
        X["condition"]
        .str.extract(r"j0*(\d+)", expand=False)
        .astype(int)
    )

    X_feat = (
        X.drop(columns=["condition", "video"])
         .fillna(0.0)
    )

    # ---------- Train / Test ----------
    Xtr, Xte, ytr, yte = train_test_split(
        X_feat, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # ---------- Random Forest ----------
    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf.fit(Xtr, ytr)

    # ---------- Evaluation ----------
    yp = rf.predict(Xte)

    print("\n=== Classification Report ===")
    print(classification_report(yte, yp))

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(yte, yp))


if __name__ == "__main__":
    main()
