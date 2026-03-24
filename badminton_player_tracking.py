"""
=============================================================================
BADMINTON POSE TRACKING  —  Stage 1: Build the Pose Database
=============================================================================
Detects the two players per frame, runs YOLOv8-Pose, saves:
  • pose_database.csv       — raw keypoints  (x, y, confidence) per frame/player
  • pose_database_norm.csv  — normalised keypoint vectors  (used by search engine)
  • output_final.mp4        — annotated video

Normalisation strategy
----------------------
1. Anchor  : mid-point of left-hip (11) and right-hip (12)
2. Scale   : torso length  = dist(neck-mid → hip-mid)
             neck-mid is average of left-shoulder(5) and right-shoulder(6)
3. Rotation: align the shoulder–hip axis to be vertical (optional, disabled by
             default – set ALIGN_ROTATION=True to enable)

COCO 17-keypoint order (YOLOv8 default)
  0 Nose          1 L-Eye         2 R-Eye
  3 L-Ear         4 R-Ear         5 L-Shoulder
  6 R-Shoulder    7 L-Elbow       8 R-Elbow
  9 L-Wrist      10 R-Wrist      11 L-Hip
 12 R-Hip        13 L-Knee       14 R-Knee
 15 L-Ankle      16 R-Ankle
=============================================================================
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ==========================================================
# CONFIGURATION
# ==========================================================

VIDEO_PATH        = "input.mp4"
OUTPUT_VIDEO      = "output_final.mp4"
CSV_RAW           = "pose_database.csv"
CSV_NORM          = "pose_database_norm.csv"

PERSON_MODEL      = "yolov8n.pt"
POSE_MODEL        = "yolov8n-pose.pt"

PROCESS_WIDTH     = 1024
PROCESS_HEIGHT    = 512

CONF              = 0.4
MAX_PLAYERS       = 2
KP_CONF_THRESH    = 0.3    # keypoints below this confidence are zeroed out
ALIGN_ROTATION    = False  # rotate so torso is vertical before saving

# COCO indices used for normalisation
IDX_L_SHOULDER    = 5
IDX_R_SHOULDER    = 6
IDX_L_HIP         = 11
IDX_R_HIP         = 12
N_KP              = 17


# ==========================================================
# LOAD MODELS
# ==========================================================

person_model = YOLO(PERSON_MODEL)
pose_model   = YOLO(POSE_MODEL)


# ==========================================================
# INTERACTIVE COURT SELECTION
# ==========================================================

selected_points = []

# Plain ASCII name — avoids Windows UTF-8 encoding mismatch between
# namedWindow / setMouseCallback / imshow (the root cause of the blank window bug)
COURT_WIN = "Select Court [click 4+ corners, ENTER=confirm, R=reset]"

def mouse_callback(event, x, y, flags, param):
    global selected_points
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_points.append((x, y))
        print(f"  Point added: ({x}, {y})")

def select_court_polygon(frame):
    clone = frame.copy()

    # All three calls use the SAME variable — no typo / encoding divergence possible
    cv2.namedWindow(COURT_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(COURT_WIN, frame.shape[1], frame.shape[0])
    cv2.setMouseCallback(COURT_WIN, mouse_callback)

    print("\n  >> Court selection window is open.")
    print("  >> Click the 4 court corners on the VIDEO FRAME window.")
    print("  >> Press ENTER when done, R to reset points.\n")

    while True:
        display = clone.copy()

        for pt in selected_points:
            cv2.circle(display, pt, 5, (0, 0, 255), -1)

        if len(selected_points) > 1:
            pts_arr = np.array(selected_points, dtype=np.int32)
            cv2.polylines(display, [pts_arr], False, (255, 0, 0), 2)

        # Instruction overlay (top-left)
        cv2.putText(display,
                    f"Points: {len(selected_points)}/4+   ENTER=confirm  R=reset",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow(COURT_WIN, display)   # same variable

        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(selected_points) >= 4:   # ENTER
            print(f"  Court confirmed with {len(selected_points)} points.")
            break
        if key == ord('r'):
            selected_points.clear()
            print("  Points reset.")

    cv2.destroyAllWindows()
    return np.array(selected_points, dtype=np.int32)


# ==========================================================
# COURT FILTERING  —  at least 2/3 bottom-edge points inside
# ==========================================================

def is_player_inside(box, polygon):
    x1, y1, x2, y2 = box
    w = x2 - x1
    test_pts = [
        (x1 + 0.2 * w, y2),
        (x1 + 0.5 * w, y2),
        (x1 + 0.8 * w, y2),
    ]
    inside = sum(
        cv2.pointPolygonTest(polygon, (int(px), int(py)), False) >= 0
        for px, py in test_pts
    )
    return inside >= 2


# ==========================================================
# POSE NORMALISATION
# ==========================================================

def normalise_keypoints(kp_xy: np.ndarray, kp_conf: np.ndarray) -> np.ndarray | None:
    """
    Parameters
    ----------
    kp_xy  : (17, 2) float32 — pixel coords relative to crop
    kp_conf: (17,)   float32 — detection confidence per keypoint

    Returns
    -------
    norm_vec : (17*2,) float32 — normalised, flattened keypoint vector
               or None if anchor/scale cannot be computed
    """
    # Zero-out low-confidence keypoints
    kp = kp_xy.copy().astype(np.float32)
    kp[kp_conf < KP_CONF_THRESH] = 0.0

    # Anchor: hip midpoint  (need both hips)
    l_hip  = kp[IDX_L_HIP]
    r_hip  = kp[IDX_R_HIP]
    l_sh   = kp[IDX_L_SHOULDER]
    r_sh   = kp[IDX_R_SHOULDER]

    if (np.all(l_hip == 0) or np.all(r_hip == 0) or
            np.all(l_sh == 0) or np.all(r_sh == 0)):
        return None

    hip_mid  = (l_hip  + r_hip)  / 2.0
    neck_mid = (l_sh   + r_sh)   / 2.0

    torso_len = np.linalg.norm(neck_mid - hip_mid)
    if torso_len < 1e-3:
        return None

    # Translate so hip-mid is origin
    kp_centred = kp - hip_mid

    # Optional: rotate so torso axis points up
    if ALIGN_ROTATION:
        torso_vec = neck_mid - hip_mid
        angle = np.arctan2(torso_vec[0], torso_vec[1])   # rotate to +y
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        kp_centred = (R @ kp_centred.T).T

    # Scale by torso length
    kp_norm = kp_centred / torso_len

    # Flatten to 1-D vector
    return kp_norm.flatten()


# ==========================================================
# VIDEO SETUP
# ==========================================================

cap = cv2.VideoCapture(VIDEO_PATH)

ret, first_frame = cap.read()
if not ret:
    print("Error: cannot read video.")
    exit()

first_frame = cv2.resize(first_frame, (PROCESS_WIDTH, PROCESS_HEIGHT))

print("\nClick the four (or more) court boundary corners.")
print("Press ENTER when done — press R to reset.\n")
court_polygon = select_court_polygon(first_frame)

if len(court_polygon) < 4:
    print("Invalid court selection — exiting.")
    exit()

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

fps    = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps,
                         (PROCESS_WIDTH, PROCESS_HEIGHT))

previous_centers = {}
raw_records       = []   # for CSV_RAW
norm_records      = []   # for CSV_NORM
frame_id          = 0

print("Processing video …  (press ESC to stop early)\n")


# ==========================================================
# MAIN LOOP
# ==========================================================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))

    # ── Person tracking ──────────────────────────────────────
    results = person_model.track(
        frame,
        persist=True,
        classes=[0],
        conf=CONF,
        tracker="bytetrack.yaml",
        verbose=False
    )

    detections = []

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            if not is_player_inside((x1, y1, x2, y2), court_polygon):
                continue

            cx = (x1 + x2) / 2
            cy = y2
            motion = 0.0
            if track_id in previous_centers:
                px, py = previous_centers[track_id]
                motion = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            previous_centers[track_id] = (cx, cy)

            detections.append((track_id, (x1, y1, x2, y2), motion))

    # Keep top-2 by motion, then sort left-to-right
    detections = sorted(detections, key=lambda d: d[2], reverse=True)[:MAX_PLAYERS]
    detections = sorted(detections, key=lambda d: (d[1][0] + d[1][2]) / 2)

    final_players = [
        ("Player_Left"  if i == 0 else "Player_Right", tid, box)
        for i, (tid, box, _) in enumerate(detections)
    ]

    # ── Pose estimation per player ────────────────────────────
    for label, track_id, box in final_players:
        x1, y1, x2, y2 = map(int, box)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        pose_res = pose_model(crop, verbose=False)

        if (
            pose_res
            and pose_res[0].keypoints is not None
            and pose_res[0].keypoints.xy is not None
            and len(pose_res[0].keypoints.xy) > 0
        ):
            kp_xy   = pose_res[0].keypoints.xy.cpu().numpy()[0]   # (17, 2)
            kp_conf = pose_res[0].keypoints.conf.cpu().numpy()[0] # (17,)

            # ── Raw record  (bbox in full-frame pixel coords) ──
            raw_records.append({
                "frame"    : frame_id,
                "player_id": label,
                "bbox_x1"  : x1,
                "bbox_y1"  : y1,
                "bbox_x2"  : x2,
                "bbox_y2"  : y2,
                "keypoints": list(zip(
                    kp_xy[:, 0].tolist(),
                    kp_xy[:, 1].tolist(),
                    kp_conf.tolist()
                ))
            })

            # ── Normalised record ──
            norm_vec = normalise_keypoints(kp_xy, kp_conf)
            if norm_vec is not None:
                norm_row = {
                    "frame"    : frame_id,
                    "player_id": label,
                }
                for i, v in enumerate(norm_vec):
                    norm_row[f"kp_{i}"] = v
                norm_records.append(norm_row)

            # ── Draw skeleton ──
            for (kx, ky), kc in zip(kp_xy, kp_conf):
                if kc > KP_CONF_THRESH:
                    cv2.circle(frame, (x1 + int(kx), y1 + int(ky)), 3, (0, 255, 0), -1)

        else:
            raw_records.append({
                "frame"    : frame_id,
                "player_id": label,
                "bbox_x1"  : x1,
                "bbox_y1"  : y1,
                "bbox_x2"  : x2,
                "bbox_y2"  : y2,
                "keypoints": None
            })

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # ── Draw court polygon ────────────────────────────────────
    cv2.polylines(frame, [court_polygon], True, (255, 0, 0), 2)

    out.write(frame)
    cv2.imshow("Badminton Tracker", frame)
    frame_id += 1

    if cv2.waitKey(1) & 0xFF == 27:   # ESC
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# ==========================================================
# SAVE CSVs
# ==========================================================

pd.DataFrame(raw_records).to_csv(CSV_RAW, index=False)
print(f"Raw CSV saved   : {CSV_RAW}  ({len(raw_records)} rows)")

if norm_records:
    pd.DataFrame(norm_records).to_csv(CSV_NORM, index=False)
    print(f"Norm CSV saved  : {CSV_NORM}  ({len(norm_records)} rows)")
else:
    print("Warning: no normalisable poses found — CSV_NORM not created.")

print(f"Video saved     : {OUTPUT_VIDEO}")
print("Stage 1 complete — run pose_similarity_search.py to query.\n")