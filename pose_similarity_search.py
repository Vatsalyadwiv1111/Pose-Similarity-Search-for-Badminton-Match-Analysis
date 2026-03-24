"""
=============================================================================
BADMINTON POSE SIMILARITY SEARCH  —  Stage 2: Query Engine
=============================================================================
Given a pre-built normalised pose database (pose_database_norm.csv) and the
original video (input.mp4), this script lets you:

  Mode A — Query by (frame_number, player_id):
      python pose_similarity_search.py --frame 120 --player Player_Left

  Mode B — Query by external image:
      python pose_similarity_search.py --image query.jpg

Outputs
-------
  • Console  : Top-10 matches with frame number, player ID, similarity score
  • Image    : top10_results.jpg  — 3×4 grid  (query + top-10 thumbnails)
  • CSV      : top10_results.csv  — machine-readable ranked list

Similarity metric
-----------------
Cosine similarity on the 34-D normalised keypoint vector (17 joints × (x, y)).
Normalisation anchors each pose at the hip midpoint and scales by torso length,
making the descriptor invariant to player size and position in the frame.

Cosine similarity is preferred over raw Euclidean distance because:
  • It captures the *shape* of the pose (joint angles / relative positions)
    rather than absolute displacements.
  • It is scale-invariant after normalisation.
  • Values ∈ [−1, 1] → easy threshold (>0.90 = very similar pose).

COCO 17-keypoint order (YOLOv8 default)
  0 Nose          1 L-Eye         2 R-Eye
  3 L-Ear         4 R-Ear         5 L-Shoulder
  6 R-Shoulder    7 L-Elbow       8 R-Elbow
  9 L-Wrist      10 R-Wrist      11 L-Hip
 12 R-Hip        13 L-Knee       14 R-Knee
 15 L-Ankle      16 R-Ankle
=============================================================================
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ==========================================================
# CONFIGURATION  — edit paths here if needed
# ==========================================================

VIDEO_PATH   = "input.mp4"
CSV_NORM     = "pose_database_norm.csv"
CSV_RAW      = "pose_database.csv"
POSE_MODEL   = "yolov8n-pose.pt"

OUTPUT_IMG   = "top10_results.jpg"
OUTPUT_CSV   = "top10_results.csv"

TOP_K        = 10
THUMB_W      = 320      # thumbnail width  in result grid
THUMB_H      = 400      # thumbnail height in result grid
KP_CONF_THRESH = 0.3

# COCO indices used for normalisation (must match tracking script)
IDX_L_SHOULDER = 5
IDX_R_SHOULDER = 6
IDX_L_HIP      = 11
IDX_R_HIP      = 12
N_KP           = 17


# ==========================================================
# POSE NORMALISATION  (identical to tracking script)
# ==========================================================

def normalise_keypoints(kp_xy: np.ndarray, kp_conf: np.ndarray) -> np.ndarray | None:
    kp = kp_xy.copy().astype(np.float32)
    kp[kp_conf < KP_CONF_THRESH] = 0.0

    l_hip  = kp[IDX_L_HIP];   r_hip = kp[IDX_R_HIP]
    l_sh   = kp[IDX_L_SHOULDER]; r_sh = kp[IDX_R_SHOULDER]

    if (np.all(l_hip == 0) or np.all(r_hip == 0) or
            np.all(l_sh == 0) or np.all(r_sh == 0)):
        return None

    hip_mid   = (l_hip + r_hip) / 2.0
    neck_mid  = (l_sh  + r_sh ) / 2.0
    torso_len = np.linalg.norm(neck_mid - hip_mid)
    if torso_len < 1e-3:
        return None

    kp_norm = (kp - hip_mid) / torso_len
    return kp_norm.flatten()


# ==========================================================
# COSINE SIMILARITY
# ==========================================================

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def batch_cosine_similarity(query: np.ndarray,
                             matrix: np.ndarray) -> np.ndarray:
    """Vectorised cosine similarity of query (D,) vs matrix (N, D)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe  = np.where(norms < 1e-9, 1.0, norms)
    normed = matrix / safe
    q_norm = query / (np.linalg.norm(query) + 1e-9)
    return (normed @ q_norm).astype(np.float32)


# ==========================================================
# DATABASE LOADER
# ==========================================================

def load_database(csv_path: str):
    """
    Returns
    -------
    meta   : DataFrame with columns [frame, player_id]
    matrix : (N, 34) float32 normalised keypoint matrix
    """
    if not Path(csv_path).exists():
        print(f"[ERROR] Norm CSV not found: {csv_path}")
        print("  → Run badminton_player_tracking.py first to build the database.")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    kp_cols = [c for c in df.columns if c.startswith("kp_")]
    if len(kp_cols) != N_KP * 2:
        print(f"[ERROR] Expected {N_KP*2} keypoint columns, found {len(kp_cols)}.")
        sys.exit(1)

    matrix = df[kp_cols].values.astype(np.float32)
    meta   = df[["frame", "player_id"]].copy()

    print(f"[DB] Loaded {len(df)} pose entries from '{csv_path}'")
    return meta, matrix


# ==========================================================
# FRAME EXTRACTOR
# ==========================================================

def extract_frame(video_path: str, frame_no: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


# ==========================================================
# COCO SKELETON  —  limb pairs + per-group colours
# ==========================================================

# Each tuple: (kp_index_A, kp_index_B, BGR_colour)
SKELETON_LIMBS = [
    # Head
    (0,  1,  (255, 200,   0)),   # nose  → L-eye
    (0,  2,  (255, 200,   0)),   # nose  → R-eye
    (1,  3,  (255, 160,   0)),   # L-eye → L-ear
    (2,  4,  (255, 160,   0)),   # R-eye → R-ear
    # Torso
    (5,  6,  (  0, 255, 255)),   # L-shoulder → R-shoulder
    (5, 11,  (  0, 200, 255)),   # L-shoulder → L-hip
    (6, 12,  (  0, 200, 255)),   # R-shoulder → R-hip
    (11,12,  (  0, 255, 255)),   # L-hip      → R-hip
    # Left arm
    (5,  7,  (  0, 255,   0)),   # L-shoulder → L-elbow
    (7,  9,  (  0, 200,   0)),   # L-elbow    → L-wrist
    # Right arm
    (6,  8,  (255,   0, 200)),   # R-shoulder → R-elbow
    (8, 10,  (200,   0, 160)),   # R-elbow    → R-wrist
    # Left leg
    (11,13,  ( 80, 200, 255)),   # L-hip   → L-knee
    (13,15,  ( 40, 150, 255)),   # L-knee  → L-ankle
    # Right leg
    (12,14,  (255, 100,  80)),   # R-hip   → R-knee
    (14,16,  (255,  60,  40)),   # R-knee  → R-ankle
]

# Per-keypoint dot colour  (same group logic)
KP_COLOURS = [
    (255, 220,   0),   # 0  Nose
    (255, 200,   0),   # 1  L-Eye
    (255, 200,   0),   # 2  R-Eye
    (255, 160,   0),   # 3  L-Ear
    (255, 160,   0),   # 4  R-Ear
    (  0, 255,   0),   # 5  L-Shoulder
    (255,   0, 200),   # 6  R-Shoulder
    (  0, 230,   0),   # 7  L-Elbow
    (230,   0, 180),   # 8  R-Elbow
    (  0, 200,   0),   # 9  L-Wrist
    (200,   0, 150),   # 10 R-Wrist
    (  0, 200, 255),   # 11 L-Hip
    (  0, 200, 255),   # 12 R-Hip
    ( 80, 200, 255),   # 13 L-Knee
    (255, 100,  80),   # 14 R-Knee
    ( 40, 150, 255),   # 15 L-Ankle
    (255,  60,  40),   # 16 R-Ankle
]


def draw_skeleton(img: np.ndarray,
                  kp_xy: np.ndarray,
                  kp_conf: np.ndarray,
                  conf_thresh: float = KP_CONF_THRESH) -> np.ndarray:
    """
    Draw COCO skeleton on img (in-place copy) with improved visibility.
    Includes thick bones with black borders and alpha blending.
    kp_xy must already be scaled to match img dimensions.
    """
    out = img.copy()
    overlay = img.copy()
    h, w = out.shape[:2]

    # Scale with image: slightly thicker to pop out more
    DOT_RADIUS = max(3, int(min(h, w) * 0.012))   # ~1.2% of shorter side
    LINE_THICK = max(2, int(min(h, w) * 0.008))   # ~0.8% of shorter side
    BORDER_THICK = LINE_THICK + 2

    # ── Limbs first (joints drawn on top) ──
    for (a, b, colour) in SKELETON_LIMBS:
        if kp_conf[a] < conf_thresh or kp_conf[b] < conf_thresh:
            continue
        xa, ya = int(kp_xy[a][0]), int(kp_xy[a][1])
        xb, yb = int(kp_xy[b][0]), int(kp_xy[b][1])
        if (xa == 0 and ya == 0) or (xb == 0 and yb == 0):
            continue
        
        # Draw background black border for the limb
        cv2.line(overlay, (xa, ya), (xb, yb), (0, 0, 0), BORDER_THICK, cv2.LINE_AA)
        # Draw the colored limb over the border
        cv2.line(overlay, (xa, ya), (xb, yb), colour, LINE_THICK, cv2.LINE_AA)

    # ── Joints ──
    for i, ((x, y), c) in enumerate(zip(kp_xy, kp_conf)):
        if c < conf_thresh or (x == 0 and y == 0):
            continue
        cx, cy = int(x), int(y)
        # 1px thicker black ring
        cv2.circle(overlay, (cx, cy), DOT_RADIUS + 1, (0, 0, 0),     -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), DOT_RADIUS,     KP_COLOURS[i], -1, cv2.LINE_AA)

    # Blend the overlay to make it look smooth and integrated
    alpha = 0.90
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)

    return out


# ==========================================================
# CROP + KEYPOINTS  (returns raw data; drawing happens after resize)
# ==========================================================

def get_crop_and_keypoints(video_path: str,
                            frame_no: int,
                            player_id: str,
                            raw_csv: str):
    """
    Returns (crop_bgr, kp_xy, kp_conf) where:
      crop_bgr  — raw player crop, NO skeleton drawn yet
      kp_xy     — (17,2) float32, in crop pixel coords
      kp_conf   — (17,)  float32

    Caller must:
      1. Resize crop to display size
      2. Scale kp_xy by (new_w/old_w, new_h/old_h)
      3. Call draw_skeleton(resized_crop, scaled_kp_xy, kp_conf)

    Returns (fallback_frame, None, None) on any failure.
    """
    import ast

    blank = np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8)

    frame = extract_frame(video_path, frame_no)
    if frame is None:
        return blank, None, None
    frame = cv2.resize(frame, (1024, 512))

    if not Path(raw_csv).exists():
        return frame, None, None

    try:
        df  = pd.read_csv(raw_csv)
        row = df[(df["frame"] == frame_no) & (df["player_id"] == player_id)]
        if row.empty:
            return frame, None, None

        r = row.iloc[0]

        if not {"bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(df.columns):
            return frame, None, None

        pad = 15
        bbox_x1_orig = int(r["bbox_x1"])
        bbox_y1_orig = int(r["bbox_y1"])

        x1 = max(0,              bbox_x1_orig - pad)
        y1 = max(0,              bbox_y1_orig - pad)
        x2 = min(frame.shape[1], int(r["bbox_x2"]) + pad)
        y2 = min(frame.shape[0], int(r["bbox_y2"]) + pad)

        if x2 <= x1 or y2 <= y1:
            return frame, None, None

        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return frame, None, None

        # Parse keypoints — stored as coords relative to the ORIGINAL tight bbox
        kp_raw = r.get("keypoints", None)
        is_null = pd.isna(kp_raw) if not isinstance(kp_raw, str) else False
        if is_null:
            return crop, None, None

        kps     = ast.literal_eval(str(kp_raw))
        kp_xy   = np.array([[x, y] for (x, y, _) in kps], dtype=np.float32)
        kp_conf = np.array([c       for (_, _, c) in kps], dtype=np.float32)

        # ── KEY FIX: keypoints are crop-relative to the tight bbox (no padding).
        # Our crop starts pad pixels earlier, so shift kp coords by the actual
        # padding that was applied on each side.
        actual_pad_x = bbox_x1_orig - x1   # 0 if clamped at left edge, else pad
        actual_pad_y = bbox_y1_orig - y1   # 0 if clamped at top edge, else pad
        kp_xy[:, 0] += actual_pad_x
        kp_xy[:, 1] += actual_pad_y

        return crop, kp_xy, kp_conf

    except Exception as e:
        print(f"[WARN] get_crop_and_keypoints failed (frame {frame_no}): {e}")
        return frame, None, None


# ==========================================================
# QUERY — MODE A:  frame + player_id
# ==========================================================

def query_by_frame(frame_no: int,
                   player_id: str,
                   meta: pd.DataFrame,
                   matrix: np.ndarray) -> np.ndarray | None:
    """
    Looks up the normalised vector for (frame_no, player_id) from the DB.
    """
    mask = (meta["frame"] == frame_no) & (meta["player_id"] == player_id)
    if not mask.any():
        print(f"[ERROR] Frame {frame_no} / {player_id} not found in database.")
        return None
    idx = mask.idxmax()
    return matrix[idx]


# ==========================================================
# TOP-K SEARCH
# ==========================================================

def search(query_vec: np.ndarray,
           meta: pd.DataFrame,
           matrix: np.ndarray,
           top_k: int = TOP_K) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        rank | frame | player_id | similarity
    sorted by similarity descending.
    """
    scores = batch_cosine_similarity(query_vec, matrix)
    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_idx, start=1):
        results.append({
            "rank"      : rank,
            "frame"     : int(meta.iloc[idx]["frame"]),
            "player_id" : meta.iloc[idx]["player_id"],
            "similarity": round(float(scores[idx]), 4),
        })
    return pd.DataFrame(results)


# ==========================================================
# VISUALISATION
# ==========================================================

def make_result_grid(query_img: np.ndarray,
                     results_df: pd.DataFrame,
                     video_path: str,
                     raw_csv: str,
                     output_path: str,
                     query_frame: int | None = None,
                     query_player: str | None = None,
                     query_kp_xy: np.ndarray | None = None,
                     query_kp_conf: np.ndarray | None = None,
                     thumb_w: int = THUMB_W,
                     thumb_h: int = THUMB_H) -> None:
    """
    Creates a 3-column × 4-row grid:
      Cell 0      : query crop with skeleton overlay  (labelled QUERY)
      Cells 1-10  : top-10 results, each with skeleton overlay
    Saves to output_path as a JPEG.
    """

    # ── Similarity → colour bar (green = high, red = low) ──
    def sim_colour(score: float) -> tuple:
        g = int(255 * max(0.0, min(1.0, score)))
        r = 255 - g
        return (0, g, r)   # BGR

    def add_banner(thumb: np.ndarray, label: str,
                   score: float | None = None) -> np.ndarray:
        """Burn a semi-transparent label strip + coloured score bar at the bottom."""
        h, w = thumb.shape[:2]
        banner_h = 48

        # Semi-transparent dark strip
        overlay = thumb.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.60, thumb, 0.40, 0, thumb)

        # Label text
        cv2.putText(thumb, label, (5, h - banner_h + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

        if score is not None:
            # Colour-coded similarity score
            col = sim_colour(score)
            score_str = f"sim: {score:.4f}"
            cv2.putText(thumb, score_str, (5, h - banner_h + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

            # Thin colour bar along the very bottom
            bar_w = int(w * max(0.0, min(1.0, score)))
            cv2.rectangle(thumb, (0, h - 4), (bar_w, h), col, -1)

        return thumb

    def make_cell(crop: np.ndarray,
                  kp_xy: np.ndarray | None,
                  kp_conf: np.ndarray | None,
                  label: str,
                  score: float | None = None) -> np.ndarray:
        """
        1. Resize crop to thumbnail dims
        2. Scale keypoint coords proportionally
        3. Draw skeleton (crisp, correct size)
        4. Add label banner
        """
        orig_h, orig_w = crop.shape[:2]
        cell = cv2.resize(crop, (thumb_w, thumb_h))

        if kp_xy is not None and kp_conf is not None:
            # Scale kp coords from original crop space → thumbnail space
            scale_x = thumb_w / max(orig_w, 1)
            scale_y = thumb_h / max(orig_h, 1)
            kp_scaled       = kp_xy.copy()
            kp_scaled[:, 0] = kp_xy[:, 0] * scale_x
            kp_scaled[:, 1] = kp_xy[:, 1] * scale_y
            cell = draw_skeleton(cell, kp_scaled, kp_conf)

        return add_banner(cell, label, score)

    n_cols  = 3
    n_rows  = 4
    n_cells = n_cols * n_rows
    cells   = []

    # ── Cell 0: QUERY ─────────────────────────────────────────
    q_crop   = query_img.copy()
    q_kp_xy  = query_kp_xy
    q_kp_conf= query_kp_conf

    # If Mode A — fetch from CSV instead of re-using external image
    if q_kp_xy is None and query_frame is not None and query_player is not None:
        q_crop, q_kp_xy, q_kp_conf = get_crop_and_keypoints(
            video_path, query_frame, query_player, raw_csv
        )

    cells.append(make_cell(q_crop, q_kp_xy, q_kp_conf, "QUERY"))

    # ── Cells 1-10: Results ────────────────────────────────────
    for _, row in results_df.iterrows():
        crop, kp_xy, kp_conf = get_crop_and_keypoints(
            video_path, int(row["frame"]), row["player_id"], raw_csv
        )
        label = (f"#{int(row['rank'])}  F{int(row['frame'])}  "
                 f"{row['player_id'].replace('Player_', 'P')}")
        cells.append(make_cell(crop, kp_xy, kp_conf, label, float(row["similarity"])))

    # ── Pad blanks ─────────────────────────────────────────────
    blank = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
    while len(cells) < n_cells:
        cells.append(blank)

    # ── Assemble grid ──────────────────────────────────────────
    rows_imgs = [
        np.hstack(cells[r * n_cols: r * n_cols + n_cols])
        for r in range(n_rows)
    ]
    grid = np.vstack(rows_imgs)

    cv2.imwrite(output_path, grid)
    print(f"[Output] Visualisation saved -> {output_path}  ({grid.shape[1]}x{grid.shape[0]})")


# ==========================================================
# MAIN
# ==========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Badminton Pose Similarity Search"
    )
    parser.add_argument("--frame" , type=int,
                        help="Query frame number (Mode A)")
    parser.add_argument("--player", type=str,
                        choices=["Player_Left", "Player_Right"],
                        help="Query player ID (Mode A)")
    parser.add_argument("--image" , type=str,
                        help="Path to external query image (Mode B)")
    parser.add_argument("--video" , type=str, default=VIDEO_PATH,
                        help=f"Video path (default: {VIDEO_PATH})")
    parser.add_argument("--db"    , type=str, default=CSV_NORM,
                        help=f"Normalised CSV (default: {CSV_NORM})")
    parser.add_argument("--raw"   , type=str, default=CSV_RAW,
                        help=f"Raw CSV for crop extraction (default: {CSV_RAW})")
    parser.add_argument("--topk"  , type=int, default=TOP_K,
                        help=f"Number of results (default: {TOP_K})")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load database ─────────────────────────────────────────
    meta, matrix = load_database(args.db)

    # ── Build query vector ────────────────────────────────────
    query_vec    = None
    query_img    = None
    query_kp_xy  = None
    query_kp_conf= None
    query_frame  = None
    query_player = None

    if args.image:
        # Mode B — external image
        print(f"\n[Mode B] Query by image: {args.image}")
        model   = YOLO(POSE_MODEL)
        raw_img = cv2.imread(args.image)
        if raw_img is None:
            print(f"[ERROR] Could not read image: {args.image}")
            sys.exit(1)

        res = model(raw_img, verbose=False)
        if (res and res[0].keypoints is not None and
                res[0].keypoints.xy is not None and
                len(res[0].keypoints.xy) > 0):
            query_kp_xy   = res[0].keypoints.xy.cpu().numpy()[0]
            query_kp_conf = res[0].keypoints.conf.cpu().numpy()[0]
            query_vec = normalise_keypoints(query_kp_xy, query_kp_conf)
            if query_vec is None:
                print("[ERROR] Could not normalise query pose (anchor KPs missing).")
                sys.exit(1)
            print("[Query] Pose extracted and normalised from image.")
        else:
            print("[ERROR] No person detected in query image.")
            sys.exit(1)

        query_img = raw_img   # raw — skeleton drawn inside make_result_grid

    elif args.frame is not None and args.player:
        # Mode A — frame + player
        print(f"\n[Mode A] Query: frame={args.frame}, player={args.player}")
        query_frame  = args.frame
        query_player = args.player
        query_vec    = query_by_frame(args.frame, args.player, meta, matrix)
        q_crop, _, _ = get_crop_and_keypoints(
            args.video, args.frame, args.player, args.raw
        )
        query_img = q_crop
        if query_img is None:
            query_img = np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8)

    else:
        print("\n[ERROR] Provide either:\n"
              "  --frame <N> --player <Player_Left|Player_Right>\n"
              "  --image <path>")
        sys.exit(1)

    if query_vec is None:
        print("[ERROR] Could not build query vector — aborting.")
        sys.exit(1)

    # ── Search ────────────────────────────────────────────────
    results = search(query_vec, meta, matrix, top_k=args.topk)

    # ── Print results ─────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Top-{args.topk} Similar Poses")
    print(f"{'─'*55}")
    print(f"  {'Rank':>4}  {'Frame':>6}  {'Player':<16}  {'Similarity':>10}")
    print(f"{'─'*55}")
    for _, row in results.iterrows():
        print(f"  {int(row['rank']):>4}  {int(row['frame']):>6}  "
              f"{row['player_id']:<16}  {row['similarity']:>10.4f}")
    print(f"{'─'*55}\n")

    # ── Save CSV ──────────────────────────────────────────────
    results.to_csv(OUTPUT_CSV, index=False)
    print(f"[Output] Results CSV saved -> {OUTPUT_CSV}")

    # ── Visualise ─────────────────────────────────────────────
    make_result_grid(
        query_img    = query_img,
        results_df   = results,
        video_path   = args.video,
        raw_csv      = args.raw,
        output_path  = OUTPUT_IMG,
        query_frame  = query_frame,
        query_player = query_player,
        query_kp_xy  = query_kp_xy,
        query_kp_conf= query_kp_conf,
    )

    print("\nDone!\n")


if __name__ == "__main__":
    main()