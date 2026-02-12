import pandas as pd
import matplotlib.pyplot as plt

# ----------------
# load
# ----------------
df = pd.read_csv("results/summary_by_condition.csv")

# ----------------
# Mean Error 계산
# (1) 마커별 평균 → (2) 마커 전체 평균
# ----------------

marker_mean = (
    df.groupby(
        ["injected_joint", "injected_percent", "id"]
    )["mean"]
    .mean()
)

mean_err = (
    marker_mean
    .groupby(["injected_joint", "injected_percent"])
    .mean()
    .reset_index(name="mean_error")
    .rename(columns={"injected_joint": "joint"})
)

# ----------------
# plot
# ----------------
plt.figure(figsize=(6, 4))

for j, s in mean_err.groupby("joint"):
    s = s.sort_values("injected_percent")

    plt.plot(
        s["injected_percent"],
        s["mean_error"],
        marker="o",
        linewidth=2,
        label=f"Joint {j}"
    )

plt.xlabel("Injected Percent (%)")
plt.ylabel("Mean Error (px)")
plt.title("Mean Error vs Injected Percent")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
