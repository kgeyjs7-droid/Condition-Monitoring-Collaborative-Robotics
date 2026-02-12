import os
import re
import glob
import cv2
import numpy as np
import pandas as pd


# =========================================================
# ArUco 마커 중심 추출
# =========================================================
def extract_aruco_df(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100),
        cv2.aruco.DetectorParameters()
    )

    rows = []
    frame = 0

    while True:
        ret, img = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None:
            for mid, c in zip(ids.flatten(), corners):
                pts = c.reshape(4, 2)
                x, y = pts.mean(axis=0)

                rows.append({
                    "frame": frame,
                    "time": frame / fps,
                    "id": int(mid),
                    "x": float(x),
                    "y": float(y),
                })

        frame += 1

    cap.release()
    return pd.DataFrame(rows)


# =========================================================
# 정상 reference 생성
# =========================================================
def build_normal_reference(video_paths):
    dfs = [extract_aruco_df(vp) for vp in video_paths]

    return (
        pd.concat(dfs, ignore_index=True)
          .groupby(["frame", "id"], as_index=False)
          .agg(
              time_n=("time", "mean"),
              x_n=("x", "mean"),
              y_n=("y", "mean")
          )
    )


# =========================================================
# fault 폴더명 파싱
# =========================================================
def parse_condition(name):
    m = re.search(r"j\s*0*(\d+)[_\-]?\s*0*(\d+)p", name, re.I)
    if not m:
        raise ValueError(f"Invalid condition name: {name}")
    return int(m.group(1)), int(m.group(2))


# =========================================================
# fault vs normal 비교
# =========================================================
def compare_fault(ref, fault_df):
    df = ref.merge(
        fault_df[["frame", "id", "time", "x", "y"]],
        on=["frame", "id"],
        how="inner"
    )

    df = df.rename(columns={"time": "time_f", "x": "x_f", "y": "y_f"})
    df["error"] = np.hypot(df.x_f - df.x_n, df.y_f - df.y_n)
    return df


# =========================================================
# 메인
# =========================================================
def main():
    ROOT = "."
    NORMAL_DIR = "normal"
    FAULT_DIR = "fault"
    OUT_DIR = "results"

    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- 정상 reference ----------
    normal_videos = glob.glob(f"{ROOT}/{NORMAL_DIR}/*.mp4")
    if not normal_videos:
        raise RuntimeError("No normal videos found")

    print("[NORMAL] building reference")
    normal_ref = build_normal_reference(sorted(normal_videos))
    normal_ref.to_csv(f"{OUT_DIR}/normal_reference.csv", index=False)

    # ---------- fault ----------
    all_rows = []
    summary_rows = []

    for fd in sorted(glob.glob(f"{ROOT}/{FAULT_DIR}/*")):
        if not os.path.isdir(fd):
            continue

        cond = os.path.basename(fd)
        inj_joint, inj_pct = parse_condition(cond)

        for vp in sorted(glob.glob(f"{fd}/*.mp4")):
            print(f"[FAULT] {cond} / {os.path.basename(vp)}")

            fdf = extract_aruco_df(vp)
            cmp = compare_fault(normal_ref, fdf)

            cmp = cmp.assign(
                condition=cond,
                video=os.path.basename(vp),
                injected_joint=inj_joint,
                injected_percent=inj_pct
            )
            all_rows.append(cmp)

            summary_rows.append(
                cmp.groupby("id")["error"]
                   .agg(mean="mean", max="max", std="std")
                   .reset_index()
                   .assign(
                       condition=cond,
                       video=os.path.basename(vp),
                       injected_joint=inj_joint,
                       injected_percent=inj_pct
                   )
            )

    # ---------- 저장 ----------
    pd.concat(all_rows, ignore_index=True) \
      .to_csv(f"{OUT_DIR}/all_fault_errors.csv", index=False)

    pd.concat(summary_rows, ignore_index=True) \
      .to_csv(f"{OUT_DIR}/summary_by_condition.csv", index=False)

    print("\n[DONE]")
    print(f"- {OUT_DIR}/normal_reference.csv")
    print(f"- {OUT_DIR}/all_fault_errors.csv")
    print(f"- {OUT_DIR}/summary_by_condition.csv")


if __name__ == "__main__":
    main()
