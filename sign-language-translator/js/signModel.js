/**
 * SignSequenceModel - Shared in-browser engine for the trained Spatio-Temporal
 * model (`model/trained_mlp.json`, format "SignAI-SeqMLP-v2").
 *
 * Feature extraction here MUST stay 1-to-1 with `training/sign_features.py`.
 *
 * Usage (global singleton `signModel`):
 *   const r = signModel.update(landmarks);   // call once per frame (cached per landmarks ref)
 *   r => { label, prob, margin, probs, motion, coverageMs } | null
 */
class SignSequenceModel {
  constructor(url = 'model/trained_mlp.json') {
    this.url = url;
    this.model = null;
    this.ready = false;
    this.labels = [];
    this.labelTypes = {};

    // Defaults (overwritten by model file)
    this.seqLen = 16;
    this.windowMs = 1200;
    this.mirrorX = true;

    this.KEY_FRAMES = [0, 5, 10];
    this.REV_THRESHOLD = 0.03;
    this.CIRC_MIN_SPAN = 0.15;

    this.maxGapMs = 400; // hand lost longer than this -> restart sequence
    this.emaAlpha = 0.45; // probability smoothing

    this.buffer = [];
    this.smoothed = null;
    this.lastRef = null;
    this.lastResult = null;

    this.load();
  }

  async load() {
    try {
      const res = await fetch(`${this.url}?v=${Date.now()}`);
      if (!res.ok) return;
      const data = await res.json();
      if (!data || data.format !== 'SignAI-SeqMLP-v2' || !Array.isArray(data.layers)) {
        return; // legacy model -> handled by GestureClassifier v1 path
      }
      this.model = data;
      this.labels = data.labels.map(String);
      this.labelTypes = data.label_types || {};
      this.seqLen = data.seq_len || 16;
      this.windowMs = data.window_ms || 1200;
      this.mirrorX = data.mirror_x !== false;
      this.ready = true;
      console.log(
        `[SignModel] Loaded sequence model v2 (${this.labels.length} labels: ${this.labels.join(', ')})`
      );
    } catch (_) {
      // No trained model yet
    }
  }

  isReady() {
    return this.ready;
  }

  hasLabel(label) {
    return this.ready && this.labels.includes(label);
  }

  hasLetters() {
    return this.ready && this.labels.some((l) => l.length === 1);
  }

  typeOf(label) {
    return this.labelTypes[label] || (label === '_NONE_' ? 'none' : 'static');
  }

  reset() {
    this.buffer = [];
    this.smoothed = null;
    this.lastRef = null;
    this.lastResult = null;
  }

  /**
   * Push a frame and run inference. Idempotent for the same landmarks array
   * (ActionRecognizer and GestureClassifier can both call it in one frame).
   */
  update(landmarks, now = performance.now()) {
    if (!this.ready || !landmarks || landmarks.length !== 21) return null;
    if (landmarks === this.lastRef) return this.lastResult;
    this.lastRef = landmarks;

    const prev = this.buffer[this.buffer.length - 1];
    if (prev && now - prev.t > this.maxGapMs) {
      this.buffer = [];
      this.smoothed = null;
    }

    const lm = new Float64Array(63);
    for (let i = 0; i < 21; i++) {
      const p = landmarks[i];
      lm[i * 3] = this.mirrorX ? 1 - p.x : p.x;
      lm[i * 3 + 1] = p.y;
      lm[i * 3 + 2] = p.z || 0;
    }
    this.buffer.push({ t: now, lm });

    // Keep exactly one frame older than the window start (for interpolation)
    while (this.buffer.length > 2 && now - this.buffer[1].t >= this.windowMs) {
      this.buffer.shift();
    }

    const seq = this.resample(this.buffer, now);
    const { vector, motion } = this.extractFeatures(seq);
    const probs = this.forward(vector);

    if (!this.smoothed || this.smoothed.length !== probs.length) {
      this.smoothed = Float64Array.from(probs);
    } else {
      const a = this.emaAlpha;
      for (let i = 0; i < probs.length; i++) {
        this.smoothed[i] = a * probs[i] + (1 - a) * this.smoothed[i];
      }
    }

    let best = 0;
    let second = -1;
    for (let i = 1; i < this.smoothed.length; i++) {
      if (this.smoothed[i] > this.smoothed[best]) {
        second = best;
        best = i;
      } else if (second < 0 || this.smoothed[i] > this.smoothed[second]) {
        second = i;
      }
    }
    const p1 = this.smoothed[best];
    const p2 = second >= 0 ? this.smoothed[second] : 0;

    this.lastResult = {
      label: this.labels[best],
      type: this.typeOf(this.labels[best]),
      prob: p1,
      margin: p1 - p2,
      probs: this.smoothed,
      motion,
      coverageMs: now - this.buffer[0].t
    };
    return this.lastResult;
  }

  /** Best letter (single-char label) from the latest smoothed probabilities. */
  bestLetter(result) {
    if (!result) return null;
    let bi = -1;
    for (let i = 0; i < this.labels.length; i++) {
      if (this.labels[i].length === 1 && (bi < 0 || result.probs[i] > result.probs[bi])) bi = i;
    }
    return bi < 0 ? null : { letter: this.labels[bi], prob: result.probs[bi] };
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 1-to-1 port of sign_features.resample_sequence
  // ─────────────────────────────────────────────────────────────────────────
  resample(buffer, endT) {
    const T = this.seqLen;
    const W = this.windowMs;
    const n = buffer.length;
    const start = endT - W;
    const out = new Array(T);
    let j = 0;
    for (let k = 0; k < T; k++) {
      const tau = start + (W * k) / (T - 1);
      if (tau <= buffer[0].t) {
        out[k] = buffer[0].lm;
        continue;
      }
      if (tau >= buffer[n - 1].t) {
        out[k] = buffer[n - 1].lm;
        continue;
      }
      while (j < n - 2 && buffer[j + 1].t < tau) j++;
      const t0 = buffer[j].t;
      const t1 = buffer[j + 1].t;
      const a = t1 <= t0 ? 0 : (tau - t0) / (t1 - t0);
      const f0 = buffer[j].lm;
      const f1 = buffer[j + 1].lm;
      const f = new Float64Array(63);
      for (let i = 0; i < 63; i++) f[i] = f0[i] * (1 - a) + f1[i] * a;
      out[k] = f;
    }
    return out;
  }

  countReversals(values) {
    let rev = 0;
    let prev = 0;
    for (let i = 1; i < values.length; i++) {
      const d = values[i] - values[i - 1];
      if (Math.abs(d) < this.REV_THRESHOLD) continue;
      const s = d > 0 ? 1 : -1;
      if (prev !== 0 && s !== prev) rev++;
      prev = s;
    }
    return rev;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 1-to-1 port of sign_features.extract_features
  // ─────────────────────────────────────────────────────────────────────────
  extractFeatures(seq) {
    const T = seq.length;
    const X = (f, i) => f[i * 3];
    const Y = (f, i) => f[i * 3 + 1];
    const Z = (f, i) => f[i * 3 + 2];

    const scales = new Float64Array(T);
    let sSum = 0;
    for (let t = 0; t < T; t++) {
      const f = seq[t];
      scales[t] = Math.max(1e-3, Math.hypot(X(f, 9) - X(f, 0), Y(f, 9) - Y(f, 0)));
      sSum += scales[t];
    }
    const sAvg = Math.max(1e-3, sSum / T);
    const last = seq[T - 1];

    const nFeat = 63 + 42 * this.KEY_FRAMES.length + 5 * T + 10;
    const v = new Float64Array(nFeat);
    let o = 0;

    // 1) Latest full pose
    const sl = scales[T - 1];
    for (let i = 0; i < 21; i++) {
      v[o++] = (X(last, i) - X(last, 0)) / sl;
      v[o++] = (Y(last, i) - Y(last, 0)) / sl;
      v[o++] = (Z(last, i) - Z(last, 0)) / sl;
    }

    // 2) Key-frame shapes (xy)
    for (const k of this.KEY_FRAMES) {
      const f = seq[k];
      for (let i = 0; i < 21; i++) {
        v[o++] = (X(f, i) - X(f, 0)) / scales[k];
        v[o++] = (Y(f, i) - Y(f, 0)) / scales[k];
      }
    }

    // 3) Trajectory
    for (let t = 0; t < T; t++) {
      const f = seq[t];
      v[o++] = (X(f, 9) - X(last, 9)) / sAvg;
      v[o++] = (Y(f, 9) - Y(last, 9)) / sAvg;
      v[o++] = (X(f, 8) - X(last, 8)) / sAvg;
      v[o++] = (Y(f, 8) - Y(last, 8)) / sAvg;
      v[o++] = scales[t] / sAvg - 1;
    }

    // 4) Motion summary
    const mx = new Float64Array(T);
    const my = new Float64Array(T);
    const ix = new Float64Array(T);
    const iy = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      mx[t] = X(seq[t], 9) / sAvg;
      my[t] = Y(seq[t], 9) / sAvg;
      ix[t] = X(seq[t], 8) / sAvg;
      iy[t] = Y(seq[t], 8) / sAvg;
    }
    const span = (a) => {
      let mn = Infinity;
      let mxv = -Infinity;
      for (const x of a) {
        if (x < mn) mn = x;
        if (x > mxv) mxv = x;
      }
      return mxv - mn;
    };
    const spanMx = span(mx);
    const spanMy = span(my);
    const spanIx = span(ix);
    const spanIy = span(iy);

    let path9 = 0;
    let path8 = 0;
    for (let t = 1; t < T; t++) {
      path9 += Math.hypot(mx[t] - mx[t - 1], my[t] - my[t - 1]);
      path8 += Math.hypot(ix[t] - ix[t - 1], iy[t] - iy[t - 1]);
    }

    let circ = 0;
    if (Math.max(spanMx, spanMy) >= this.CIRC_MIN_SPAN) {
      let cx = 0;
      let cy = 0;
      for (let t = 0; t < T; t++) {
        cx += mx[t];
        cy += my[t];
      }
      cx /= T;
      cy /= T;
      let cum = 0;
      let prev = null;
      for (let t = 0; t < T; t++) {
        const ang = Math.atan2(my[t] - cy, mx[t] - cx);
        if (prev !== null) {
          let d = ang - prev;
          while (d > Math.PI) d -= 2 * Math.PI;
          while (d < -Math.PI) d += 2 * Math.PI;
          cum += d;
        }
        prev = ang;
      }
      circ = Math.abs(cum) / (2 * Math.PI);
    }

    v[o++] = spanMx;
    v[o++] = spanMy;
    v[o++] = spanIx;
    v[o++] = spanIy;
    v[o++] = path9;
    v[o++] = path8;
    v[o++] = circ;
    v[o++] = this.countReversals(mx) / 5;
    v[o++] = this.countReversals(my) / 5;
    v[o++] = this.countReversals(ix) / 5;

    return { vector: v, motion: Math.max(path9, path8) };
  }

  /** MLP forward pass (StandardScaler -> Dense/BatchNorm layers -> softmax). */
  forward(vec) {
    const { scaler, layers } = this.model;
    let x = new Float64Array(vec.length);
    for (let j = 0; j < vec.length; j++) {
      x[j] = (vec[j] - (scaler.mean[j] || 0)) / (scaler.scale[j] || 1);
    }
    for (const layer of layers) {
      if (layer.type === 'Dense') {
        const { W, b } = layer;
        const out = new Float64Array(b.length);
        for (let o = 0; o < b.length; o++) {
          let s = b[o];
          for (let i = 0; i < x.length; i++) s += x[i] * W[i][o];
          out[o] = layer.activation === 'relu' ? Math.max(0, s) : s;
        }
        if (layer.activation === 'softmax') {
          let m = -Infinity;
          for (const val of out) if (val > m) m = val;
          let sum = 0;
          for (let o = 0; o < out.length; o++) {
            out[o] = Math.exp(out[o] - m);
            sum += out[o];
          }
          for (let o = 0; o < out.length; o++) out[o] /= sum || 1;
        }
        x = out;
      } else if (layer.type === 'BatchNorm') {
        for (let i = 0; i < x.length; i++) x[i] = x[i] * layer.scale[i] + layer.offset[i];
      }
    }
    return x;
  }
}

// Global shared instance
const signModel = new SignSequenceModel();
