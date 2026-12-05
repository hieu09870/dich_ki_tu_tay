/**
 * GestureClassifier - Classifies MediaPipe hand landmarks into ASL alphabet letters.
 * Global class loaded via script tag (not ES module).
 *
 * Uses purely geometric / heuristic rules – no TensorFlow model required.
 * Each recognised letter is returned together with a confidence score.
 */
class GestureClassifier {
  constructor() {
    /**
     * MediaPipe hand-landmark indices.
     * See: https://google.github.io/mediapipe/solutions/hands#hand-landmark-model
     */
    this.LANDMARKS = {
      WRIST: 0,
      THUMB_CMC: 1,
      THUMB_MCP: 2,
      THUMB_IP: 3,
      THUMB_TIP: 4,
      INDEX_MCP: 5,
      INDEX_PIP: 6,
      INDEX_DIP: 7,
      INDEX_TIP: 8,
      MIDDLE_MCP: 9,
      MIDDLE_PIP: 10,
      MIDDLE_DIP: 11,
      MIDDLE_TIP: 12,
      RING_MCP: 13,
      RING_PIP: 14,
      RING_DIP: 15,
      RING_TIP: 16,
      PINKY_MCP: 17,
      PINKY_PIP: 18,
      PINKY_DIP: 19,
      PINKY_TIP: 20
    };

    /** @type {Object|null} Custom trained MLP model exported by train_model.py */
    this.trainedModel = null;
    this.loadTrainedModel();
  }

  /**
   * Automatically attempt to load custom trained neural network weights
   * from `model/trained_mlp.json` if the user has run `train_model.py`.
   */
  async loadTrainedModel() {
    try {
      const res = await fetch(`model/trained_mlp.json?v=${Date.now()}`);
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.format === 'SignAI-MLP-v1' && Array.isArray(data.layers)) {
        this.trainedModel = data;
        console.log(
          `[GestureClassifier] Loaded custom trained Neural Network (${data.labels.length} classes: ${data.labels.join(', ')})`
        );
      }
    } catch (_) {
      // No custom trained model yet — use built-in geometric heuristics
    }
  }

  /**
   * Run forward pass of the custom trained MLP neural network in pure JS.
   *
   * @param {Array<{x:number, y:number, z:number}>} landmarks
   * @returns {{letter: string, confidence: number}|null}
   */
  predictWithTrainedModel(landmarks) {
    if (!this.trainedModel || !landmarks || landmarks.length !== 21) return null;

    const { scaler, layers, labels, num_features } = this.trainedModel;
    if (!scaler || !layers || !labels || labels.length < 2) return null;

    const featDim = num_features || scaler.mean.length || 63;
    let x = new Float32Array(featDim);

    if (featDim === 78) {
      // 78D Spatio-Temporal Feature Vector (static pose extraction)
      const wrist = landmarks[0];
      const mcp = landmarks[9];
      const handScale = Math.max(
        0.05,
        Math.hypot(mcp.x - wrist.x, mcp.y - wrist.y)
      );

      for (let i = 0; i < 21; i++) {
        x[i * 3] = (landmarks[i].x - wrist.x) / handScale;
        x[i * 3 + 1] = (landmarks[i].y - wrist.y) / handScale;
        x[i * 3 + 2] = ((landmarks[i].z || 0) - (wrist.z || 0)) / handScale;
      }

      const thumbTipDist = Math.hypot(
        landmarks[4].x - landmarks[5].x,
        landmarks[4].y - landmarks[5].y
      );
      const thumbIpDist = Math.hypot(
        landmarks[3].x - landmarks[5].x,
        landmarks[3].y - landmarks[5].y
      );
      const thumbExt = thumbTipDist > thumbIpDist * 1.08 ? 1.0 : 0.0;

      let extCount = thumbExt > 0.5 ? 1 : 0;
      const tipPipPairs = [
        [8, 6],
        [12, 10],
        [16, 14],
        [20, 18]
      ];
      for (const [tipIdx, pipIdx] of tipPipPairs) {
        if (landmarks[tipIdx].y < landmarks[pipIdx].y) {
          extCount += 1;
        }
      }
      x[75] = thumbExt;
      x[76] = extCount / 5.0;
      x[77] = 0.0;
    } else {
      // Legacy 63D raw coordinates
      for (let i = 0; i < 21; i++) {
        x[i * 3] = landmarks[i].x;
        x[i * 3 + 1] = landmarks[i].y;
        x[i * 3 + 2] = landmarks[i].z || 0;
      }
    }

    for (let j = 0; j < featDim; j++) {
      const s = scaler.scale[j] || 1;
      x[j] = (x[j] - (scaler.mean[j] || 0)) / s;
    }

    // 2. Forward pass through Dense & BatchNorm layers
    for (const layer of layers) {
      if (layer.type === 'Dense') {
        const W = layer.W; // [in_dim][out_dim]
        const b = layer.b; // [out_dim]
        const inDim = x.length;
        const outDim = b.length;
        const out = new Float32Array(outDim);

        for (let o = 0; o < outDim; o++) {
          let sum = b[o];
          for (let i = 0; i < inDim; i++) {
            sum += x[i] * W[i][o];
          }
          out[o] = layer.activation === 'relu' ? Math.max(0, sum) : sum;
        }

        if (layer.activation === 'softmax') {
          let maxVal = -Infinity;
          for (let o = 0; o < outDim; o++) {
            if (out[o] > maxVal) maxVal = out[o];
          }
          let expSum = 0;
          for (let o = 0; o < outDim; o++) {
            out[o] = Math.exp(out[o] - maxVal);
            expSum += out[o];
          }
          for (let o = 0; o < outDim; o++) {
            out[o] /= expSum || 1;
          }
        }
        x = out;
      } else if (layer.type === 'BatchNorm') {
        const { scale, offset } = layer;
        for (let i = 0; i < x.length; i++) {
          x[i] = x[i] * scale[i] + offset[i];
        }
      }
    }

    // 3. Find argmax probability among single-letter labels (A-Z)
    let bestIdx = -1;
    let bestProb = 0;
    for (let i = 0; i < x.length; i++) {
      const lbl = String(labels[i] || '');
      if (lbl.length === 1 && x[i] > bestProb) {
        bestProb = x[i];
        bestIdx = i;
      }
    }

    if (bestIdx >= 0 && bestProb >= 0.80 && labels[bestIdx]) {
      return {
        letter: String(labels[bestIdx]),
        confidence: Math.min(0.99, Number(bestProb.toFixed(2)))
      };
    }

    return null;
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  /**
   * Classify hand landmarks into an ASL letter.
   *
   * @param {Array<{x:number, y:number, z:number}>} landmarks - 21 hand landmarks
   * @returns {{letter: string, confidence: number}|null}
   */
  classify(landmarks) {
    if (!landmarks || landmarks.length !== 21) return null;

    const features = this.extractFeatures(landmarks);
    return this.matchGesture(features, landmarks);
  }

  /**
   * Extract a feature object from raw landmarks.
   *
   * @param {Array<{x:number, y:number, z:number}>} landmarks
   * @returns {Object} features
   */
  extractFeatures(landmarks) {
    return {
      fingersExtended: this.getFingersExtended(landmarks),
      fingerCurls: this.getFingerCurls(landmarks),
      thumbPosition: this.getThumbPosition(landmarks),
      fingerSpread: this.getFingerSpread(landmarks),
      handOrientation: this.getHandOrientation(landmarks)
    };
  }

  // ---------------------------------------------------------------------------
  // Geometry helpers
  // ---------------------------------------------------------------------------

  /**
   * Euclidean distance between two 3-D landmark points.
   * @param {{x:number,y:number,z:number}} p1
   * @param {{x:number,y:number,z:number}} p2
   * @returns {number}
   */
  distance(p1, p2) {
    const dx = p1.x - p2.x;
    const dy = p1.y - p2.y;
    const dz = (p1.z || 0) - (p2.z || 0);
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  /**
   * Angle (in degrees) at point p2 formed by the vectors p2→p1 and p2→p3.
   *
   * @param {{x:number,y:number,z:number}} p1
   * @param {{x:number,y:number,z:number}} p2 – vertex
   * @param {{x:number,y:number,z:number}} p3
   * @returns {number} angle in degrees [0, 180]
   */
  angleBetween(p1, p2, p3) {
    const v1 = { x: p1.x - p2.x, y: p1.y - p2.y, z: (p1.z || 0) - (p2.z || 0) };
    const v2 = { x: p3.x - p2.x, y: p3.y - p2.y, z: (p3.z || 0) - (p2.z || 0) };

    const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    const mag1 = Math.sqrt(v1.x * v1.x + v1.y * v1.y + v1.z * v1.z);
    const mag2 = Math.sqrt(v2.x * v2.x + v2.y * v2.y + v2.z * v2.z);

    if (mag1 === 0 || mag2 === 0) return 0;

    // Clamp to [-1, 1] to handle floating-point rounding
    const cosAngle = Math.max(-1, Math.min(1, dot / (mag1 * mag2)));
    return (Math.acos(cosAngle) * 180) / Math.PI;
  }

  // ---------------------------------------------------------------------------
  // Feature extraction
  // ---------------------------------------------------------------------------

  /**
   * Determine which fingers are extended.
   *
   * Thumb:  extended when thumb_tip is further from index_mcp than thumb_ip is.
   * Others: extended when tip.y < pip.y  (image y goes downward) AND the
   *         angle at PIP is fairly straight (> 150°).
   *
   * @param {Array} landmarks
   * @returns {boolean[]} [thumb, index, middle, ring, pinky]
   */
  getFingersExtended(landmarks) {
    const L = this.LANDMARKS;

    // --- Thumb ---
    // A simple heuristic: thumb is "extended" when its tip is further from
    // the index MCP than its IP joint is.
    const thumbTipDist = this.distance(landmarks[L.THUMB_TIP], landmarks[L.INDEX_MCP]);
    const thumbIpDist = this.distance(landmarks[L.THUMB_IP], landmarks[L.INDEX_MCP]);
    const thumbExtended = thumbTipDist > thumbIpDist;

    // --- Other four fingers ---
    // Finger structure: [MCP, PIP, DIP, TIP]
    const fingerDefs = [
      [L.INDEX_MCP, L.INDEX_PIP, L.INDEX_DIP, L.INDEX_TIP],
      [L.MIDDLE_MCP, L.MIDDLE_PIP, L.MIDDLE_DIP, L.MIDDLE_TIP],
      [L.RING_MCP, L.RING_PIP, L.RING_DIP, L.RING_TIP],
      [L.PINKY_MCP, L.PINKY_PIP, L.PINKY_DIP, L.PINKY_TIP]
    ];

    const results = [thumbExtended];

    for (const [mcp, pip, dip, tip] of fingerDefs) {
      const tipAbovePip = landmarks[tip].y < landmarks[pip].y; // tip is higher
      const pipAngle = this.angleBetween(
        landmarks[mcp],
        landmarks[pip],
        landmarks[dip]
      );
      // Extended if tip is above PIP and the PIP angle is fairly straight
      results.push(tipAbovePip && pipAngle > 150);
    }

    return results;
  }

  /**
   * Get curl amount for each finger (0 = straight, 1 = fully curled).
   * Based on the angle at the PIP joint normalised to [0, 1].
   *
   * Mapping: 180° → curl 0  (straight);  60° → curl 1  (fully curled).
   *
   * @param {Array} landmarks
   * @returns {number[]} [thumb, index, middle, ring, pinky]
   */
  getFingerCurls(landmarks) {
    const L = this.LANDMARKS;

    // For the thumb we use the IP joint angle (CMC-MCP is not very useful)
    const thumbAngle = this.angleBetween(
      landmarks[L.THUMB_MCP],
      landmarks[L.THUMB_IP],
      landmarks[L.THUMB_TIP]
    );

    const fingerAngles = [
      thumbAngle,
      this.angleBetween(landmarks[L.INDEX_MCP], landmarks[L.INDEX_PIP], landmarks[L.INDEX_DIP]),
      this.angleBetween(landmarks[L.MIDDLE_MCP], landmarks[L.MIDDLE_PIP], landmarks[L.MIDDLE_DIP]),
      this.angleBetween(landmarks[L.RING_MCP], landmarks[L.RING_PIP], landmarks[L.RING_DIP]),
      this.angleBetween(landmarks[L.PINKY_MCP], landmarks[L.PINKY_PIP], landmarks[L.PINKY_DIP])
    ];

    return fingerAngles.map((angle) => {
      // curl = 1 − (angle − 60) / 120,  clamped to [0, 1]
      const curl = 1 - (angle - 60) / 120;
      return Math.max(0, Math.min(1, curl));
    });
  }

  /**
   * Classify the thumb position relative to the palm.
   *
   * @param {Array} landmarks
   * @returns {'side'|'across'|'between'|'up'|'down'}
   */
  getThumbPosition(landmarks) {
    const L = this.LANDMARKS;

    const thumbTip = landmarks[L.THUMB_TIP];
    const indexPip = landmarks[L.INDEX_PIP];
    const indexMcp = landmarks[L.INDEX_MCP];
    const middleMcp = landmarks[L.MIDDLE_MCP];
    const ringMcp = landmarks[L.RING_MCP];
    const wrist = landmarks[L.WRIST];

    // Direction from wrist to middle MCP (rough palm direction)
    const palmDy = middleMcp.y - wrist.y;

    // Horizontal range of the curled fingers
    const fingerMinX = Math.min(indexMcp.x, ringMcp.x);
    const fingerMaxX = Math.max(indexMcp.x, ringMcp.x);

    // Check if thumb tip is between index and middle at the MCP level
    const betweenFingers =
      thumbTip.y < indexMcp.y &&
      thumbTip.y > middleMcp.y &&
      thumbTip.x > Math.min(indexMcp.x, middleMcp.x) &&
      thumbTip.x < Math.max(indexMcp.x, middleMcp.x);

    if (betweenFingers) {
      return 'between';
    }

    // 'across': thumb tip overlaps the finger area (y near index PIP, x in finger range)
    const acrossFingers =
      Math.abs(thumbTip.y - indexPip.y) < 0.06 &&
      thumbTip.x > fingerMinX - 0.02 &&
      thumbTip.x < fingerMaxX + 0.02;

    if (acrossFingers) {
      return 'across';
    }

    // 'up' / 'down': compare thumb tip to wrist vertically
    if (thumbTip.y < wrist.y - 0.15) return 'up';
    if (thumbTip.y > wrist.y + 0.05) return 'down';

    // Default: thumb is to the side
    return 'side';
  }

  /**
   * Get normalised spread distances between adjacent finger tips.
   * Distances are divided by hand size (wrist → middle_mcp) for scale invariance.
   *
   * @param {Array} landmarks
   * @returns {number[]} [index-middle, middle-ring, ring-pinky]
   */
  getFingerSpread(landmarks) {
    const L = this.LANDMARKS;

    // Hand size reference
    const handSize = this.distance(landmarks[L.WRIST], landmarks[L.MIDDLE_MCP]);
    if (handSize === 0) return [0, 0, 0];

    return [
      this.distance(landmarks[L.INDEX_TIP], landmarks[L.MIDDLE_TIP]) / handSize,
      this.distance(landmarks[L.MIDDLE_TIP], landmarks[L.RING_TIP]) / handSize,
      this.distance(landmarks[L.RING_TIP], landmarks[L.PINKY_TIP]) / handSize
    ];
  }

  /**
   * Get the overall hand orientation based on the wrist → middle_mcp vector.
   *
   * @param {Array} landmarks
   * @returns {'up'|'down'|'left'|'right'}
   */
  getHandOrientation(landmarks) {
    const L = this.LANDMARKS;

    const dx = landmarks[L.MIDDLE_MCP].x - landmarks[L.WRIST].x;
    const dy = landmarks[L.MIDDLE_MCP].y - landmarks[L.WRIST].y;

    // Determine the dominant axis
    if (Math.abs(dy) >= Math.abs(dx)) {
      // Vertical dominant.  Remember: y increases downward in image coords.
      return dy < 0 ? 'up' : 'down';
    }
    // Horizontal dominant
    return dx < 0 ? 'left' : 'right';
  }

  // ---------------------------------------------------------------------------
  // Gesture matching – cascading decision tree
  // ---------------------------------------------------------------------------

  /**
   * Match extracted features to an ASL letter.
   *
   * The decision tree is organised by the number of extended fingers, then
   * refined with spread, orientation, thumb position, etc.
   *
   * @param {Object} features
   * @param {Array}  landmarks – raw landmarks for extra checks
   * @returns {{letter: string, confidence: number}|null}
   */
  matchGesture(features, landmarks) {
    // 0a. Trained Spatio-Temporal sequence model v2 (shared with ActionRecognizer)
    if (typeof signModel !== 'undefined' && signModel.isReady() && landmarks) {
      const r = signModel.update(landmarks);
      if (r && signModel.hasLetters()) {
        // Model says "no sign" or a word action -> no letter
        if ((r.label === '_NONE_' || r.label.length > 1) && r.prob >= 0.6) {
          return null;
        }
        if (r.label.length === 1 && r.prob >= 0.75 && r.margin >= 0.3) {
          return { letter: r.label, confidence: Math.min(0.99, Number(r.prob.toFixed(2))) };
        }
        // Model unsure -> fall through to geometric heuristics (covers untrained letters)
      }
    }

    // 0b. Legacy v1 model (63/78 features) if user has not retrained yet
    if (this.trainedModel && landmarks) {
      const mlpResult = this.predictWithTrainedModel(landmarks);
      if (mlpResult && mlpResult.confidence >= 0.82) {
        return mlpResult;
      }
    }

    const [thumb, index, middle, ring, pinky] = features.fingersExtended;
    const curls = features.fingerCurls;
    const spread = features.fingerSpread;
    const orientation = features.handOrientation;
    const thumbPos = features.thumbPosition;
    const L = this.LANDMARKS;

    // Convenience: count how many fingers are extended
    const extendedCount = [thumb, index, middle, ring, pinky].filter(Boolean).length;

    // ================================================================
    // 5 fingers extended
    // ================================================================
    if (extendedCount === 5) {
      // B – four fingers together + thumb curled is handled below at 4 ext.
      // With all 5 extended, check for partial curl → C or O.

      // C: all fingers partially curled (curl 0.3–0.7), forming C-shape
      const allPartiallyCurled = curls.every((c) => c >= 0.2 && c <= 0.75);
      if (allPartiallyCurled) {
        return { letter: 'C', confidence: 0.85 };
      }

      // Otherwise no specific 5-finger letter identified
      // (open hand could be '5' in number signs but not a letter)
    }

    // ================================================================
    // 4 fingers extended
    // ================================================================
    if (extendedCount === 4) {
      // B: index + middle + ring + pinky extended, thumb curled, fingers together
      if (!thumb && index && middle && ring && pinky) {
        return { letter: 'B', confidence: 0.90 };
      }

      // F: middle + ring + pinky (+ thumb?) extended, index + thumb form circle
      // Handled below with special check
    }

    // ================================================================
    // 3 fingers extended
    // ================================================================
    if (extendedCount === 3) {
      // W: index + middle + ring extended, thumb + pinky curled
      if (!thumb && index && middle && ring && !pinky) {
        return { letter: 'W', confidence: 0.92 };
      }

      // F: middle + ring + pinky extended, thumb & index form circle (tips close)
      if (!index && middle && ring && pinky) {
        const thumbIndexDist = this.distance(
          landmarks[L.THUMB_TIP],
          landmarks[L.INDEX_TIP]
        );
        const handSize = this.distance(landmarks[L.WRIST], landmarks[L.MIDDLE_MCP]);
        if (handSize > 0 && thumbIndexDist / handSize < 0.5) {
          return { letter: 'F', confidence: 0.88 };
        }
      }

      // K: index + middle extended + thumb extended between them
      if (thumb && index && middle && !ring && !pinky) {
        if (thumbPos === 'between') {
          return { letter: 'K', confidence: 0.85 };
        }
      }
    }

    // ================================================================
    // 2 fingers extended
    // ================================================================
    if (extendedCount === 2) {
      // --- Thumb + pinky → Y ---
      if (thumb && !index && !middle && !ring && pinky) {
        return { letter: 'Y', confidence: 0.95 };
      }

      // --- Thumb + index ---
      if (thumb && index && !middle && !ring && !pinky) {
        // L: L-shape – roughly 90° angle between thumb and index
        const angle = this.angleBetween(
          landmarks[L.THUMB_TIP],
          landmarks[L.THUMB_MCP],
          landmarks[L.INDEX_TIP]
        );
        // L-shape has a wide angle between thumb and index
        if (angle > 50) {
          // G: thumb + index, hand sideways
          if (orientation === 'left' || orientation === 'right') {
            return { letter: 'G', confidence: 0.85 };
          }
          // Q: thumb + index, hand pointing down
          if (orientation === 'down') {
            return { letter: 'Q', confidence: 0.80 };
          }
          // Default L
          return { letter: 'L', confidence: 0.92 };
        }
      }

      // --- Index + middle extended ---
      if (!thumb && index && middle && !ring && !pinky) {
        // H: hand pointing sideways
        if (orientation === 'left' || orientation === 'right') {
          return { letter: 'H', confidence: 0.85 };
        }

        // R: fingers crossed – index tip crosses the line of middle finger
        const indexTipX = landmarks[L.INDEX_TIP].x;
        const middleTipX = landmarks[L.MIDDLE_TIP].x;
        const indexMcpX = landmarks[L.INDEX_MCP].x;
        const middleMcpX = landmarks[L.MIDDLE_MCP].x;
        // If the relative order of tip x-coords has flipped vs MCP x-coords
        const mcpOrder = indexMcpX < middleMcpX;
        const tipOrder = indexTipX < middleTipX;
        if (mcpOrder !== tipOrder) {
          return { letter: 'R', confidence: 0.82 };
        }

        // V vs U: distinguished by spread
        // spread[0] = distance between index and middle tips (normalised)
        if (spread[0] > 0.6) {
          // Fingers apart → V
          return { letter: 'V', confidence: 0.90 };
        }
        // Fingers together → U
        return { letter: 'U', confidence: 0.88 };
      }

      // --- Thumb + middle (or others) with index + middle + thumb = 3 already handled ---
      // K with thumb between is handled above at 3 ext.
    }

    // ================================================================
    // 1 finger extended
    // ================================================================
    if (extendedCount === 1) {
      // I: only pinky extended
      if (pinky) {
        return { letter: 'I', confidence: 0.95 };
      }

      // D: only index extended (pointing up)
      if (index) {
        return { letter: 'D', confidence: 0.90 };
      }
    }

    // ================================================================
    // 0 fingers extended – fist variants
    // ================================================================
    if (extendedCount === 0) {
      // X: index finger hooked (curl ~0.4–0.7), others fully curled
      if (curls[1] >= 0.3 && curls[1] <= 0.7 && curls[2] > 0.7 && curls[3] > 0.7 && curls[4] > 0.7) {
        return { letter: 'X', confidence: 0.78 };
      }

      // O: all fingertips close to thumb tip (form O-shape)
      const handSize = this.distance(landmarks[L.WRIST], landmarks[L.MIDDLE_MCP]);
      if (handSize > 0) {
        const indexToThumb = this.distance(landmarks[L.INDEX_TIP], landmarks[L.THUMB_TIP]) / handSize;
        const middleToThumb = this.distance(landmarks[L.MIDDLE_TIP], landmarks[L.THUMB_TIP]) / handSize;
        if (indexToThumb < 0.45 && middleToThumb < 0.55) {
          return { letter: 'O', confidence: 0.85 };
        }
      }

      // E: all fingers curled, fingertips pointing down, thumb across
      if (
        curls[1] > 0.7 && curls[2] > 0.7 && curls[3] > 0.7 && curls[4] > 0.7 &&
        thumbPos === 'across'
      ) {
        // E vs S: E has fingertips visible (tips not tucked under)
        // Heuristic: in E the fingertips are further from the wrist than in S
        const avgTipY =
          (landmarks[L.INDEX_TIP].y +
            landmarks[L.MIDDLE_TIP].y +
            landmarks[L.RING_TIP].y +
            landmarks[L.PINKY_TIP].y) /
          4;
        const avgPipY =
          (landmarks[L.INDEX_PIP].y +
            landmarks[L.MIDDLE_PIP].y +
            landmarks[L.RING_PIP].y +
            landmarks[L.PINKY_PIP].y) /
          4;
        if (avgTipY > avgPipY) {
          // Tips are below PIPs – E (fingertips curled downward and visible)
          return { letter: 'E', confidence: 0.70 };
        }
      }

      // A vs S
      // A: thumb to side of fist
      if (thumbPos === 'side') {
        return { letter: 'A', confidence: 0.80 };
      }

      // S: thumb across fingers
      if (thumbPos === 'across') {
        return { letter: 'S', confidence: 0.75 };
      }

      // P: similar to K but hand pointing down (only reached if 0 extended in
      // certain edge cases, but typically P has 2-3 fingers partially out)
      if (orientation === 'down') {
        return { letter: 'P', confidence: 0.75 };
      }

      // Fallback fist
      return { letter: 'A', confidence: 0.60 };
    }

    // ================================================================
    // C / O – partial curls with more than 0 but not cleanly categorised
    // ================================================================
    // Recheck C with looser criteria
    const allPartial = curls.every((c) => c >= 0.2 && c <= 0.8);
    if (allPartial) {
      // O: all fingertips converge near thumb tip
      const handSize = this.distance(landmarks[L.WRIST], landmarks[L.MIDDLE_MCP]);
      if (handSize > 0) {
        const avgDist =
          (this.distance(landmarks[L.INDEX_TIP], landmarks[L.THUMB_TIP]) +
            this.distance(landmarks[L.MIDDLE_TIP], landmarks[L.THUMB_TIP]) +
            this.distance(landmarks[L.RING_TIP], landmarks[L.THUMB_TIP]) +
            this.distance(landmarks[L.PINKY_TIP], landmarks[L.THUMB_TIP])) /
          (4 * handSize);

        if (avgDist < 0.5) {
          return { letter: 'O', confidence: 0.80 };
        }
      }
      return { letter: 'C', confidence: 0.78 };
    }

    // ================================================================
    // P: similar to K but hand pointing down (may have partial extension)
    // ================================================================
    if (orientation === 'down' && index && middle) {
      return { letter: 'P', confidence: 0.75 };
    }

    // ================================================================
    // Hard-to-distinguish letters: M, N, T (fist with fingers over thumb)
    // ================================================================
    // M: fist, three fingers (index, middle, ring) over thumb
    if (extendedCount <= 1 && thumbPos === 'across') {
      return { letter: 'M', confidence: 0.60 };
    }

    // N: fist, two fingers (index, middle) over thumb
    if (extendedCount <= 1) {
      return { letter: 'N', confidence: 0.60 };
    }

    // T: fist, thumb tucked between index and middle
    // J and Z are dynamic gestures (motion-based) – very hard with a single frame
    // Return best-guess with low confidence
    if (extendedCount <= 2) {
      return { letter: 'T', confidence: 0.60 };
    }

    // ================================================================
    // No match
    // ================================================================
    return null;
  }
}
