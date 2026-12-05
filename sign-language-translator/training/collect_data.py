"""
collect_data.py - Collect Spatio-Temporal sequences for Action & Letter training (v2)

Each sample is a RAW landmark sequence: SEQ_LEN frames resampled evenly over
WINDOW_MS milliseconds (see sign_features.py). Features & augmentation are
computed later by train_model.py, so the data never has to be re-collected
when the feature pipeline improves.

Labels:
  1) Conversational actions (keys 1 - 7)
       [1] XIN_CHAO    - Xin chao! (Vay tay qua lai - Dynamic)
       [2] TOI_TEN_LA  - Toi ten la (Cai + Tro + Giua - Static)
       [3] XIN_LOI     - Xin loi! (Nam tay xoa vong tron - Dynamic)
       [4] CAM_ON      - Cam on! (Dua tay tu cam ra truoc - Dynamic)
       [5] TOI_YEU_BAN - Toi yeu ban! (ILY - Static)
       [6] KHONG       - Khong! (Lac ngon tro - Dynamic)
       [7] TUYET_VOI   - Tuyet voi! (Thumbs up - Static)
  2) [8] _NONE_ - "Khong ky hieu": random hand movement / resting / transitions.
       VERY IMPORTANT to reduce false detections!
  3) Alphabet letters (keys A - Z)

Webcam Controls:
    1 - 8       : Select action label
    A - Z       : Select alphabet letter
    SPACE       : Record ONE sample (countdown -> 1.2s recording)
    TAB         : Toggle AUTO mode (records samples back-to-back continuously)
    BACKSPACE/- : Undo last sample of current label
    0 / DELETE  : Delete ALL samples of current label
    ENTER / =   : Save dataset
    ESC         : Quit

CLI:
    python collect_data.py --status
    python collect_data.py --delete XIN_CHAO A
    python collect_data.py --clear-all
"""

import argparse
import json
import os
import sys

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import time
import cv2
import numpy as np
import pandas as pd

from sign_features import (
    ACTIONS,
    NONE_LABEL,
    NUM_LANDMARKS,
    SEQ_LEN,
    WINDOW_MS,
    label_type,
    resample_sequence,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(SCRIPT_DIR, "dataset_seq.npz")
LEGACY_CSV = os.path.join(SCRIPT_DIR, "dataset.csv")

COUNTDOWN_DYNAMIC_MS = 700   # time to get ready before a dynamic clip
COUNTDOWN_STATIC_MS = 250
AUTO_REST_MS = 500           # pause between clips in AUTO mode
MIN_FRAMES_PER_CLIP = 8

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ── Unified Hand Detector ────────────────────────────────────────────────────
class UnifiedHandDetector:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        self.use_tasks_api = not hasattr(mp, "solutions")
        if self.use_tasks_api:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            task_path = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
            if not os.path.exists(task_path):
                print("[INFO] Downloading hand_landmarker.task from Google Storage...")
                import urllib.request
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, task_path)
                print("[INFO] Model download complete.")

            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("[INFO] Initialized MediaPipe Tasks HandLandmarker successfully.")
        else:
            self.detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            print("[INFO] Initialized MediaPipe Solutions Hands successfully.")

    def process(self, frame_rgb):
        """Return a (21, 3) numpy array or None."""
        if self.use_tasks_api:
            mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
            res = self.detector.detect(mp_img)
            if res.hand_landmarks:
                return np.array([[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]], dtype=np.float64)
            return None
        res = self.detector.process(frame_rgb)
        if res.multi_hand_landmarks:
            return np.array(
                [[lm.x, lm.y, lm.z] for lm in res.multi_hand_landmarks[0].landmark], dtype=np.float64
            )
        return None

    def close(self):
        if hasattr(self.detector, "close"):
            self.detector.close()


def draw_hand_landmarks(frame, lm, color=(0, 255, 120)):
    h, w, _ = frame.shape
    pts = [(int(p[0] * w), int(p[1] * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)


# ── Dataset I/O ──────────────────────────────────────────────────────────────
def save_dataset(seqs, labels, path=SAVE_PATH):
    if not seqs:
        if os.path.exists(path):
            os.remove(path)
            print(f"[SAVE] Dataset empty -> removed {path}")
        return 0
    meta = {"seq_len": SEQ_LEN, "window_ms": WINDOW_MS, "format": "SignAI-Seq-v2"}
    np.savez_compressed(
        path,
        X=np.stack(seqs).astype(np.float32),
        y=np.array(labels, dtype=object).astype(str),
        meta=np.array(json.dumps(meta)),
    )
    print(f"[SAVE] Saved {len(seqs)} sequences to {path}")
    return len(seqs)


def _reconstruct_seq_from_legacy_row(lbl, coords, m_stats=None):
    """
    Reconstruct a (SEQ_LEN, 21, 3) sequence from a legacy 63D or 78D row.
    For dynamic actions (XIN_CHAO, XIN_LOI, KHONG, CAM_ON), uses the recorded
    motion statistics m0..m14 to synthesize the matching 16-frame trajectory.
    """
    base = coords.copy()
    seq = np.repeat(base[None], SEQ_LEN, axis=0)
    if m_stats is None or label_type(lbl) != "dynamic":
        return seq

    # Hand scale in image coordinates (~0.15)
    s_avg = max(1e-3, float(np.hypot(base[9, 0] - base[0, 0], base[9, 1] - base[0, 1])))
    span_mx = float(m_stats[0]) * s_avg
    span_my = float(m_stats[1]) * s_avg
    span_ix = float(m_stats[2]) * s_avg
    net_dx = float(m_stats[4]) * s_avg
    net_dy = float(m_stats[5]) * s_avg
    scale_ratio = float(m_stats[6])
    rev_mx = max(2.0, float(m_stats[7]) * 5.0)
    rev_ix = max(2.0, float(m_stats[9]) * 5.0)
    circ = float(m_stats[10])

    t_norm = np.linspace(0.0, 1.0, SEQ_LEN)

    if lbl == "XIN_CHAO":
        # Horizontal waving oscillation of open hand ending at `base`
        cycles = max(1.5, rev_mx / 2.0)
        phase = 2.0 * np.pi * cycles * (t_norm - 1.0)
        dx = 0.5 * span_mx * np.sin(phase)
        dy = 0.25 * span_my * np.sin(2.0 * phase)
        for t in range(SEQ_LEN):
            seq[t, :, 0] += dx[t]
            seq[t, :, 1] += dy[t]
    elif lbl == "XIN_LOI":
        # Circular rubbing motion over chest ending at `base`
        turns = max(0.85, circ)
        ang = 2.0 * np.pi * turns * (t_norm - 1.0)
        rx = 0.5 * max(span_mx, 0.35 * s_avg)
        ry = 0.5 * max(span_my, 0.35 * s_avg)
        for t in range(SEQ_LEN):
            seq[t, :, 0] += rx * (np.cos(ang[t]) - 1.0)
            seq[t, :, 1] += ry * np.sin(ang[t])
    elif lbl == "KHONG":
        # Index finger shaking side-to-side (index finger landmarks 5..8 oscillate more than wrist)
        cycles = max(1.5, rev_ix / 2.0)
        phase = 2.0 * np.pi * cycles * (t_norm - 1.0)
        dx_palm = 0.45 * span_mx * np.sin(phase)
        dx_idx = 0.5 * max(span_ix, span_mx * 1.25) * np.sin(phase)
        for t in range(SEQ_LEN):
            seq[t, :, 0] += dx_palm[t]
            for idx_lm in (6, 7, 8):
                seq[t, idx_lm, 0] = base[idx_lm, 0] + dx_idx[t]
    elif lbl == "CAM_ON":
        # Hand moving from chin downward and forward (scale increases)
        dy_total = max(net_dy, 0.4 * s_avg)
        sr = max(scale_ratio, 0.08)
        for t in range(SEQ_LEN):
            u = t_norm[t] - 1.0  # [-1 .. 0]
            sc = 1.0 + sr * u
            seq[t] = base[0] + (base - base[0]) * sc
            seq[t, :, 0] += net_dx * u
            seq[t, :, 1] += dy_total * u
    else:
        # Generic dynamic trajectory
        cycles = max(1.0, rev_mx / 2.0)
        phase = 2.0 * np.pi * cycles * (t_norm - 1.0)
        for t in range(SEQ_LEN):
            seq[t, :, 0] += 0.5 * span_mx * np.sin(phase[t])
            seq[t, :, 1] += 0.5 * span_my * np.cos(phase[t])

    return seq


def _migrate_legacy_csv():
    """Convert old dataset.csv (63 or 78 columns) into (SEQ_LEN, 21, 3) sequences."""
    src_csv = LEGACY_CSV
    backup = os.path.join(SCRIPT_DIR, "dataset_legacy_backup.csv")
    if not os.path.isfile(src_csv) and os.path.isfile(backup):
        src_csv = backup
    if not os.path.isfile(src_csv):
        return [], []
    try:
        df = pd.read_csv(src_csv)
    except Exception as e:
        print(f"[WARN] Cannot read legacy {src_csv}: {e}")
        return [], []
    if "label" not in df.columns:
        return [], []

    ncols = len(df.columns) - 1
    if ncols not in (63, 78):
        print(f"[WARN] Legacy CSV has {ncols} features - skipped.")
        return [], []

    seqs, labels = [], []
    per_label_idx = {}
    for row in df.itertuples(index=False):
        lbl = str(row[0])
        i = per_label_idx.get(lbl, 0)
        per_label_idx[lbl] = i + 1
        # old collector stored 1 original + 5 augmented copies per SPACE press
        if i % 6 != 0:
            continue
        coords = np.asarray(row[1:64], dtype=np.float64).reshape(NUM_LANDMARKS, 3)
        m_stats = np.asarray(row[64:79], dtype=np.float64) if ncols == 78 else None
        if ncols == 78:
            # wrist-centred normalised pose -> place it into image-like coordinates
            coords = coords * 0.15
            coords[:, 0] += 0.5
            coords[:, 1] += 0.6
        seq = _reconstruct_seq_from_legacy_row(lbl, coords, m_stats)
        seqs.append(seq)
        labels.append(lbl)

    if src_csv == LEGACY_CSV:
        try:
            os.replace(LEGACY_CSV, backup)
            print(f"[MIGRATE] Converted {len(seqs)} legacy samples. Old file -> {backup}")
        except Exception:
            pass
    return seqs, labels


def load_dataset(path=SAVE_PATH):
    if os.path.isfile(path):
        try:
            data = np.load(path, allow_pickle=False)
            X = data["X"]
            y = data["y"].astype(str).tolist()
            seqs = [X[i].astype(np.float64) for i in range(len(X))]
            print(f"[INFO] Loaded {len(seqs)} sequences from {path}")
            return seqs, y
        except Exception as e:
            print(f"[WARN] Could not load {path}: {e}")
            return [], []

    seqs, labels = _migrate_legacy_csv()
    if seqs:
        save_dataset(seqs, labels, path)
    return seqs, labels


def count_labels(labels):
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    return counts


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_cli_args():
    p = argparse.ArgumentParser(description="Collect / manage SignAI sequence dataset")
    p.add_argument("--status", action="store_true", help="Show sample counts and exit")
    p.add_argument("--delete", nargs="+", metavar="LABEL", help="Delete labels, e.g. --delete XIN_CHAO A 3")
    p.add_argument("--clear-all", action="store_true", help="Delete the entire dataset")
    return p.parse_args()


def print_status(labels):
    counts = count_labels(labels)
    print("\n" + "=" * 60)
    print(f"  DATASET SUMMARY ({len(labels)} sequences)")
    print("=" * 60)
    for lbl in sorted(counts):
        c = counts[lbl]
        hint = "" if c >= 20 else "  <- nen thu them (>= 20)"
        print(f"  {lbl:<12s} [{label_type(lbl):<7s}] : {c:>4d}  {'#' * min(c, 30)}{hint}")
    if NONE_LABEL not in counts:
        print(f"\n  [GOI Y] Chua co mau '{NONE_LABEL}' (phim 8). Hay thu 20-40 mau tay tu do")
        print("          de giam nhan dien nham!")
    print("=" * 60)


def handle_cli(args):
    if args.clear_all:
        if os.path.exists(SAVE_PATH):
            os.remove(SAVE_PATH)
            print(f"[DELETE] Removed {SAVE_PATH}")
        else:
            print("[INFO] Dataset already empty.")
        sys.exit(0)

    if args.delete or args.status:
        seqs, labels = load_dataset()
        if args.delete:
            targets = set()
            for item in args.delete:
                u = item.upper()
                targets.add(ACTIONS[u]["id"] if u in ACTIONS else u)
            keep = [i for i, l in enumerate(labels) if l.upper() not in targets]
            removed = len(labels) - len(keep)
            save_dataset([seqs[i] for i in keep], [labels[i] for i in keep])
            print(f"[DELETE] Removed {removed} samples for: {', '.join(sorted(targets))}")
        else:
            print_status(labels)
        sys.exit(0)


# ── Main loop ────────────────────────────────────────────────────────────────
def main():
    handle_cli(parse_cli_args())

    seqs, labels = load_dataset()
    counts = count_labels(labels)
    unsaved = False

    current_label = ACTIONS["1"]["id"]
    current_desc = ACTIONS["1"]["name"]

    # Recording state machine: idle -> countdown -> recording -> idle
    state = "idle"
    state_until = 0.0
    auto_mode = False
    rec_times, rec_frames = [], []

    status_msg = "Phim 1-8 chon HANH DONG, A-Z chon CHU. SPACE de thu, TAB = tu dong."
    status_color = (0, 255, 180)
    status_time = time.time()

    def set_status(msg, color=(0, 255, 100)):
        nonlocal status_msg, status_color, status_time
        status_msg, status_color, status_time = msg, color, time.time()
        print(f"[INFO] {msg}")

    def countdown_ms():
        return COUNTDOWN_DYNAMIC_MS if label_type(current_label) == "dynamic" else COUNTDOWN_STATIC_MS

    detector = UnifiedHandDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 66)
    print("  SignAI Sequence Collector v2  (window %d ms -> %d frames)" % (WINDOW_MS, SEQ_LEN))
    print("=" * 66)
    for k, info in ACTIONS.items():
        print(f"    [{k}] {info['id']:<12s} -> {info['name']} ({info['type'].upper()})")
    print("    [A-Z] Chu cai | SPACE thu 1 mau | TAB tu dong | BACKSPACE undo")
    print("    0 xoa nhan | ENTER luu | ESC thoat")
    print("=" * 66)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue
            now_ms = time.time() * 1000.0

            frame = cv2.flip(frame, 1)  # selfie view (JS mirrors x to match)
            lm = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand = lm is not None

            # ── State machine ────────────────────────────────────────────
            if state == "countdown" and now_ms >= state_until:
                state = "recording"
                state_until = now_ms + WINDOW_MS
                rec_times, rec_frames = [], []

            if state == "recording":
                if hand:
                    rec_times.append(now_ms)
                    rec_frames.append(lm)
                if now_ms >= state_until:
                    if len(rec_frames) >= MIN_FRAMES_PER_CLIP and (rec_times[-1] - rec_times[0]) >= WINDOW_MS * 0.7:
                        seq = resample_sequence(rec_times, rec_frames, rec_times[-1])
                        seqs.append(seq)
                        labels.append(current_label)
                        counts[current_label] = counts.get(current_label, 0) + 1
                        unsaved = True
                        set_status(f"+1 mau '{current_label}' (Tong: {counts[current_label]})")
                    else:
                        set_status("Bo mau: mat dau tay khi dang ghi. Thu lai!", (0, 80, 255))
                    if auto_mode:
                        state = "countdown"
                        state_until = now_ms + AUTO_REST_MS
                    else:
                        state = "idle"

            if hand:
                color = (0, 140, 255) if state == "recording" else (0, 255, 120)
                draw_hand_landmarks(frame, lm, color)

            # ── HUD ──────────────────────────────────────────────────────
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (640, 74), (20, 22, 35), -1)
            cv2.rectangle(overlay, (0, 400), (640, 480), (18, 20, 30), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

            ltype = label_type(current_label).upper()
            cv2.putText(frame, f"[{current_label}] {current_desc}", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
            save_tag = "CHUA LUU*" if unsaved else "da luu"
            auto_tag = "  AUTO:ON" if auto_mode else ""
            cv2.putText(frame, f"Mau: {counts.get(current_label, 0)} | Tong: {len(labels)} ({save_tag}) | {ltype}{auto_tag}",
                        (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (210, 220, 235), 1)
            cv2.putText(frame, "Hand OK" if hand else "No Hand", (540, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100) if hand else (0, 70, 255), 2)

            if state == "countdown":
                remain = max(0.0, (state_until - now_ms) / 1000.0)
                cv2.putText(frame, f"CHUAN BI... {remain:.1f}s", (200, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 3)
            elif state == "recording":
                prog = 1.0 - max(0.0, state_until - now_ms) / WINDOW_MS
                cv2.rectangle(frame, (12, 62), (628, 70), (50, 50, 70), -1)
                cv2.rectangle(frame, (12, 62), (12 + int(616 * prog), 70), (0, 165, 255), -1)
                hint = "THUC HIEN CU CHI!" if ltype == "DYNAMIC" else "GIU YEN TU THE!"
                if ltype == "NONE":
                    hint = "CU DONG TAY TU DO!"
                cv2.putText(frame, f"DANG GHI... {hint}", (12, 422),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
            elif time.time() - status_time < 3.5:
                cv2.putText(frame, status_msg[:70], (12, 422), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
            else:
                cv2.putText(frame, "[1-8] Hanh dong | [A-Z] Chu | [SPACE] Thu | [TAB] Tu dong", (12, 422),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.47, (160, 230, 255), 1)

            cv2.putText(frame, "1:XinChao 2:TenLa 3:XinLoi 4:CamOn 5:YeuBan 6:Khong 7:TuyetVoi 8:NONE",
                        (12, 446), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 220), 1)
            cv2.putText(frame, "[BACKSPACE]: Undo | [0]: Xoa nhan | [ENTER]: Luu | [ESC]: Thoat",
                        (12, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 220, 180), 1)

            cv2.imshow("SignAI Sequence Collector v2", frame)

            # ── Keys ─────────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key == 27:
                break

            ch = chr(key) if 32 <= key <= 126 else ""

            def select(label, desc):
                nonlocal current_label, current_desc, state, auto_mode
                current_label, current_desc = label, desc
                state, auto_mode = "idle", False
                set_status(f"Chon '{label}' ({counts.get(label, 0)} mau)", (0, 255, 255))

            if ch in ACTIONS:
                select(ACTIONS[ch]["id"], ACTIONS[ch]["name"])
                continue
            if ch.isalpha():
                select(ch.upper(), f"Chu cai {ch.upper()}")
                continue

            if key == 32:  # SPACE
                if state == "idle":
                    if not hand:
                        set_status("Chua thay tay! Dua tay vao khung hinh.", (0, 80, 255))
                    else:
                        state = "countdown"
                        state_until = now_ms + countdown_ms()
                continue

            if key == 9:  # TAB
                auto_mode = not auto_mode
                if auto_mode and state == "idle":
                    state = "countdown"
                    state_until = now_ms + countdown_ms()
                if not auto_mode and state == "countdown":
                    state = "idle"
                set_status("AUTO mode BAT - ghi lien tuc" if auto_mode else "AUTO mode TAT", (0, 220, 255))
                continue

            if key in (8, ord("-"), ord("_")):  # Undo
                for i in range(len(labels) - 1, -1, -1):
                    if labels[i] == current_label:
                        labels.pop(i)
                        seqs.pop(i)
                        counts = count_labels(labels)
                        unsaved = True
                        set_status(f"UNDO 1 mau '{current_label}' (Con: {counts.get(current_label, 0)})", (0, 140, 255))
                        break
                else:
                    set_status(f"'{current_label}' khong co mau de undo", (0, 165, 255))
                continue

            if key in (ord("0"), 127):  # Delete label
                n = counts.get(current_label, 0)
                keep = [i for i, l in enumerate(labels) if l != current_label]
                seqs = [seqs[i] for i in keep]
                labels = [labels[i] for i in keep]
                counts = count_labels(labels)
                unsaved = unsaved or n > 0
                set_status(f"DA XOA {n} mau cua '{current_label}'", (60, 60, 255))
                continue

            if key in (13, ord("="), ord("+")):
                save_dataset(seqs, labels)
                unsaved = False
                set_status(f"DA LUU {len(labels)} mau!", (0, 255, 180))
                continue
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    if unsaved:
        ans = input(f"\nCo thay doi chua luu ({len(labels)} mau). Luu? [Y/n] ")
        if ans.strip().lower() != "n":
            save_dataset(seqs, labels)
    print_status(labels)
    print("[INFO] Xong. Tiep theo: python train_model.py")


if __name__ == "__main__":
    main()
