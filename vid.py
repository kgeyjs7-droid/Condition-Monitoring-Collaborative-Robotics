import cv2
import os
import numpy as np

# ================================
# 설정
# ================================
VIDEO_PATH = "boot_on_20250516_175834.mp4"
OUT_VIDEO = "boot_on_20250516_175834_aruco_vis.mp4"

# ================================
# 비디오 열기
# ================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))

# ================================
# ArUco detector
# ================================
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, params)

frame_idx = 0

# ================================
# 프레임 루프
# ================================
while True:
    ret, img = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is not None:
        ids = ids.flatten()

        for mid, c in zip(ids, corners):
            pts = c.reshape(4, 2).astype(int)

            # 사각형 그리기
            cv2.polylines(
                img,
                [pts],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2
            )

            # 중심점
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)

            # ID 표시
            cv2.putText(
                img,
                f"ID {mid}",
                (pts[0][0], pts[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )

    # 프레임 번호 (선택)
    cv2.putText(
        img,
        f"Frame {frame_idx}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    writer.write(img)
    frame_idx += 1

# ================================
# 정리
# ================================
cap.release()
writer.release()

print("[DONE]")
print(f"- Saved: {OUT_VIDEO}")
