"""
sign_features.py - Shared Spatio-Temporal feature pipeline (v2).

IMPORTANT: Every function here has a 1-to-1 twin in `js/signModel.js`.
If you change anything (constants, ordering, thresholds), change both files.

Pipeline:
  raw frames (timestamp_ms, 21x3 landmarks, mirrored "selfie" convention)
    -> resample_sequence()  : fixed SEQ_LEN frames evenly spaced over the last WINDOW_MS
    -> extract_features()   : NUM_FEATURES-dim vector fed to the MLP

Time-based resampling makes the features independent of camera FPS
(Python webcam ~25 FPS vs browser 30-60 FPS).
"""

import math

import numpy as np

# ── Shared constants (keep in sync with js/signModel.js) ─────────────────────
SEQ_LEN = 16           # frames after resampling
WINDOW_MS = 1200       # temporal window covered by one sample
NUM_LANDMARKS = 21
KEY_FRAMES = (0, 5, 10)  # earlier hand-shape snapshots (xy only)
TRAJ_DIMS = 5          # per-frame trajectory values
SUMMARY_DIMS = 10
REV_THRESHOLD = 0.03   # min per-step movement (in hand-scale units) for direction reversal
CIRC_MIN_SPAN = 0.15   # below this span circularity is forced to 0 (jitter guard)

NUM_FEATURES = (
    NUM_LANDMARKS * 3                      # latest full pose (63)
    + NUM_LANDMARKS * 2 * len(KEY_FRAMES)  # key-frame poses (126)
    + TRAJ_DIMS * SEQ_LEN                  # trajectory (80)
    + SUMMARY_DIMS                         # motion summary (10)
)  # = 279

NONE_LABEL = "_NONE_"

# Conversational actions (key -> metadata). Letters A-Z are always "static".
ACTIONS = {
    "1": {"id": "XIN_CHAO",    "name": "Xin chao! (Vay tay)",         "type": "dynamic"},
    "2": {"id": "TOI_TEN_LA",  "name": "Toi ten la (Cai+Tro+Giua)",   "type": "static"},
    "3": {"id": "XIN_LOI",     "name": "Xin loi! (Nam tay xoa tron)", "type": "dynamic"},
    "4": {"id": "CAM_ON",      "name": "Cam on! (Tu cam dua ra)",     "type": "dynamic"},
    "5": {"id": "TOI_YEU_BAN", "name": "Toi yeu ban! (ILY)",          "type": "static"},
    "6": {"id": "KHONG",       "name": "Khong! (Lac ngon tro)",       "type": "dynamic"},
    "7": {"id": "TUYET_VOI",   "name": "Tuyet voi! (Thumbs up)",      "type": "static"},
    "8": {"id": NONE_LABEL,    "name": "KHONG KY HIEU (tay tu do)",   "type": "none"},
}


def label_type(label):
    """Return 'dynamic' | 'static' | 'none' for a label."""
    for info in ACTIONS.values():
        if info["id"] == label:
            return info["type"]
    return "static"


# ── Resampling ───────────────────────────────────────────────────────────────
def resample_sequence(times, frames, end_t, window_ms=WINDOW_MS, seq_len=SEQ_LEN):
    """
    Linearly interpolate frames at `seq_len` instants evenly spaced in
    [end_t - window_ms, end_t]. Instants outside the recorded range are clamped
    to the first / last frame.

    times  : ascending list of timestamps (ms)
    frames : list of (21, 3) arrays
    """
    frames = [np.asarray(f, dtype=np.float64) for f in frames]
    out = np.zeros((seq_len, NUM_LANDMARKS, 3), dtype=np.float64)
    start = end_t - window_ms
    n = len(times)
    j = 0
    for k in range(seq_len):
        tau = start + window_ms * k / (seq_len - 1)
        if tau <= times[0]:
            out[k] = frames[0]
            continue
        if tau >= times[n - 1]:
            out[k] = frames[n - 1]
            continue
        while j < n - 2 and times[j + 1] < tau:
            j += 1
        t0, t1 = times[j], times[j + 1]
        a = 0.0 if t1 <= t0 else (tau - t0) / (t1 - t0)
        out[k] = frames[j] * (1.0 - a) + frames[j + 1] * a
    return out


# ── Feature extraction ───────────────────────────────────────────────────────
def count_reversals(values, threshold=REV_THRESHOLD):
    reversals = 0
    prev = 0
    for i in range(1, len(values)):
        d = values[i] - values[i - 1]
        if abs(d) < threshold:
            continue
        s = 1 if d > 0 else -1
        if prev != 0 and s != prev:
            reversals += 1
        prev = s
    return reversals


def extract_features(seq):
    """seq: (SEQ_LEN, 21, 3) -> (NUM_FEATURES,) float32."""
    seq = np.asarray(seq, dtype=np.float64)
    T = seq.shape[0]

    scales = np.maximum(
        1e-3, np.hypot(seq[:, 9, 0] - seq[:, 0, 0], seq[:, 9, 1] - seq[:, 0, 1])
    )
    s_avg = max(1e-3, float(scales.mean()))
    last = seq[T - 1]

    parts = []

    # 1) Latest full pose, wrist-centred & scale-normalised (x, y, z interleaved)
    parts.append(((last - last[0]) / scales[T - 1]).reshape(-1))

    # 2) Key-frame hand shapes (x, y interleaved)
    for k in KEY_FRAMES:
        parts.append(((seq[k, :, :2] - seq[k, 0, :2]) / scales[k]).reshape(-1))

    # 3) Trajectory relative to the latest frame (per frame: mcpX, mcpY, tipX, tipY, scale)
    traj = np.zeros((T, TRAJ_DIMS), dtype=np.float64)
    traj[:, 0] = (seq[:, 9, 0] - last[9, 0]) / s_avg
    traj[:, 1] = (seq[:, 9, 1] - last[9, 1]) / s_avg
    traj[:, 2] = (seq[:, 8, 0] - last[8, 0]) / s_avg
    traj[:, 3] = (seq[:, 8, 1] - last[8, 1]) / s_avg
    traj[:, 4] = scales / s_avg - 1.0
    parts.append(traj.reshape(-1))

    # 4) Motion summary
    mx = seq[:, 9, 0] / s_avg
    my = seq[:, 9, 1] / s_avg
    ix = seq[:, 8, 0] / s_avg
    iy = seq[:, 8, 1] / s_avg

    span_mx = float(mx.max() - mx.min())
    span_my = float(my.max() - my.min())
    span_ix = float(ix.max() - ix.min())
    span_iy = float(iy.max() - iy.min())

    path9 = 0.0
    path8 = 0.0
    for t in range(1, T):
        path9 += math.hypot(mx[t] - mx[t - 1], my[t] - my[t - 1])
        path8 += math.hypot(ix[t] - ix[t - 1], iy[t] - iy[t - 1])

    circ = 0.0
    if max(span_mx, span_my) >= CIRC_MIN_SPAN:
        cx = float(mx.mean())
        cy = float(my.mean())
        cum = 0.0
        prev = None
        for t in range(T):
            ang = math.atan2(my[t] - cy, mx[t] - cx)
            if prev is not None:
                d = ang - prev
                while d > math.pi:
                    d -= 2 * math.pi
                while d < -math.pi:
                    d += 2 * math.pi
                cum += d
            prev = ang
        circ = abs(cum) / (2 * math.pi)

    summary = [
        span_mx, span_my, span_ix, span_iy,
        path9, path8, circ,
        count_reversals(mx) / 5.0,
        count_reversals(my) / 5.0,
        count_reversals(ix) / 5.0,
    ]
    parts.append(np.asarray(summary, dtype=np.float64))

    vec = np.concatenate(parts)
    assert vec.shape[0] == NUM_FEATURES, vec.shape
    return vec.astype(np.float32)


# ── Training-time augmentation (operates on raw sequences) ───────────────────
def augment_sequence(seq, rng):
    """Return an augmented copy of a (SEQ_LEN, 21, 3) sequence."""
    s = np.array(seq, dtype=np.float64, copy=True)
    T = s.shape[0]

    # a) Time warp (speed 0.8x - 1.25x), keeping the window anchored at "now"
    speed = rng.uniform(0.8, 1.25)
    idx = (T - 1) - (T - 1 - np.arange(T)) * speed
    idx = np.clip(idx, 0, T - 1)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    a = (idx - i0)[:, None, None]
    s = s[i0] * (1 - a) + s[i1] * a

    # b) Mirror (left hand <-> right hand)
    if rng.random() < 0.5:
        s[:, :, 0] = 1.0 - s[:, :, 0]

    # c) Motion amplitude scaling (bigger / smaller gestures)
    centroids = s[:, :, :2].mean(axis=1, keepdims=True)  # (T,1,2)
    mean_c = centroids.mean(axis=0, keepdims=True)
    amp = rng.uniform(0.75, 1.3)
    s[:, :, :2] += (centroids - mean_c) * (amp - 1.0)

    # d) Global rotation / scale / aspect around the sequence centroid
    c = s[:, :, :2].reshape(-1, 2).mean(axis=0)
    ang = math.radians(rng.uniform(-15, 15))
    ca, sa = math.cos(ang), math.sin(ang)
    xy = s[:, :, :2] - c
    rx = ca * xy[..., 0] - sa * xy[..., 1]
    ry = sa * xy[..., 0] + ca * xy[..., 1]
    g = rng.uniform(0.8, 1.2)
    s[:, :, 0] = rx * g * rng.uniform(0.92, 1.08) + c[0]
    s[:, :, 1] = ry * g * rng.uniform(0.92, 1.08) + c[1]

    # e) Tracking jitter relative to hand size
    hs = float(np.mean(np.hypot(s[:, 9, 0] - s[:, 0, 0], s[:, 9, 1] - s[:, 0, 1])))
    hs = max(hs, 1e-3)
    s[:, :, :2] += rng.normal(0, 0.02 * hs, size=(T, NUM_LANDMARKS, 2))
    s[:, :, :2] += rng.normal(0, 0.015 * hs, size=(T, 1, 2))
    s[:, :, 2] += rng.normal(0, 0.03 * hs, size=(T, NUM_LANDMARKS))
    return s
