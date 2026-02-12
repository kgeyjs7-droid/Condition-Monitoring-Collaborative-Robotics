import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier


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

    # ---------- Feature ----------
    X = build_rf_features(df)

    # ---------- Label ----------
    y = (
        X["condition"]
        .str.extract(r"j0*(\d+)", expand=False)
        .astype(int)
    )

    X_feat = (
        X.drop(columns=["condition", "video"])
         .fillna(0.0)
    )

    # ---------- PCA (kNN 입력용) ----------
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_feat)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(Xs)

    # ---------- kNN ----------
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(Xp, y)

    # ---------- decision boundary grid ----------
    xx, yy = np.meshgrid(
        np.linspace(Xp[:, 0].min() - 1, Xp[:, 0].max() + 1, 300),
        np.linspace(Xp[:, 1].min() - 1, Xp[:, 1].max() + 1, 300),
    )

    Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # ---------- Plot ----------
    plt.figure(figsize=(6, 5))
    plt.contourf(
        xx, yy, Z,
        levels=len(np.unique(y)),
        alpha=0.25
    )

    scatter = plt.scatter(
        Xp[:, 0], Xp[:, 1],
        c=y,
        edgecolor="k",
        s=35
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("kNN decision boundary")

    plt.legend(
        *scatter.legend_elements(),
        title="Joint",
        loc="best",
        fontsize=8
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
