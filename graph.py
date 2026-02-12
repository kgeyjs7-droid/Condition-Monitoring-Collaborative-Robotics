import pandas as pd
import matplotlib.pyplot as plt
import math

# ----------------
# load & parse
# ----------------
df = pd.read_csv("results/summary_by_condition.csv")

df[["joint", "percent"]] = (
    df["condition"]
    .str.extract(r"j(\d+)_(\d+)p")
    .astype(int)
)

# condition 정렬
conditions = (
    df[["condition", "joint", "percent"]]
    .drop_duplicates()
    .sort_values(["joint", "percent"])
    ["condition"]
    .tolist()
)

# joint별 y축 최대값
joint_ymax = (
    df.groupby("joint")["mean"]
      .max()
      .mul(1.05)
      .to_dict()
)

# ----------------
# plot
# ----------------
cols = 4
rows = math.ceil(len(conditions) / cols)

fig, axes = plt.subplots(
    rows, cols,
    figsize=(cols * 4, rows * 3),
    constrained_layout=True
)
axes = axes.flatten()

for ax, cond in zip(axes, conditions):
    sub = df[df.condition == cond]
    joint = sub.joint.iloc[0]

    stat = (
        sub.groupby("id", as_index=False)["mean"]
           .mean()
           .sort_values("id")
    )

    ax.bar(stat.id.astype(str), stat["mean"], color="steelblue")
    ax.set_ylim(0, joint_ymax[joint])

    ax.set_title(cond, fontsize=9)
    ax.set_xlabel("ID", fontsize=8)  
    ax.set_ylabel("Mean Error (px)", fontsize=8)

    ax.tick_params(axis="x", labelrotation=0, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", alpha=0.3)

# 남는 subplot 제거
for ax in axes[len(conditions):]:
    fig.delaxes(ax)

plt.suptitle(
    "Marker-wise Mean Error",
    fontsize=14
)
plt.show()
