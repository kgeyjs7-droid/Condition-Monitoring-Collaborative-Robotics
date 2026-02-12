import pandas as pd
import matplotlib.pyplot as plt
import math
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ================================
# 데이터 로드
# ================================
df = pd.read_csv("results/all_fault_errors.csv")

# ================================
# 보고 싶은 조건
# ================================
CONDITION = "j5_20p"
sub = df[df["condition"] == CONDITION]

if sub.empty:
    raise RuntimeError(
        f"Condition '{CONDITION}' not found.\n"
        f"Available: {sorted(df['condition'].unique())}"
    )

ids = sorted(sub["id"].unique())

# ================================
# subplot 레이아웃
# ================================
cols = 4
rows = math.ceil(len(ids) / cols)

plt.figure(figsize=(cols * 5.6, rows * 4.8))

# ================================
# 마커별 3D 궤적
# ================================
for i, mid in enumerate(ids):
    ax = plt.subplot(rows, cols, i + 1, projection="3d")
    d = sub[sub["id"] == mid].sort_values("frame")

    # Normal (blue)
    ax.plot(
        d["x_n"],
        d["y_n"],
        d["time_n"],
        color="#1f77b4",
        linewidth=1.2,
        alpha=0.8,
        label="Normal"
    )

    # Fault (orange, dashed)
    ax.plot(
        d["x_f"],
        d["y_f"],
        d["time_f"],
        linestyle="--",
        color="#ff7f0e",
        linewidth=1.6,
        alpha=0.9,
        label="Fault"
    )

    ax.set_title(f"ID {mid}", fontsize=9)

    # ===== 시각화 스타일 (기존 유지) =====
    ax.set_box_aspect((1, 1, 0.7))   # XY 강조, 시간축 압축
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    # 이미지 좌표계 보정 (y 반전)
    ax.set_ylim(ax.get_ylim()[::-1])

    # ===== 축 라벨 문자만 제거 =====
    if i % cols == 0:
        ax.set_ylabel("")            # Y 문자 제거
    if i >= (rows - 1) * cols:
        ax.set_xlabel("X", fontsize=8)   # X는 그대로
    ax.set_zlabel("")                # t 문자 제거

# ================================
# 범례 (한 번만)
# ================================
handles, labels = ax.get_legend_handles_labels()
plt.figlegend(handles, labels, loc="upper right", fontsize=8)

# ================================
# 전체 타이틀
# ================================
plt.suptitle(
    "Normal vs Fault Trajectory (3D)",
    fontsize=14,
    y=0.98
)

# 🔥 타이틀 공간 확보 (중요)
plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.show()

