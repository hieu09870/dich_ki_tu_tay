/**
 * ActionRecognizer - Detects real-world dynamic actions and word-level sign gestures.
 * Global class loaded via script tag (not ES module).
 *
 * In real sign languages (ASL / VSL), fingerspelling is only used for names and places.
 * Daily communication is built upon word-level and phrase-level actions, such as:
 *   - "Xin chào" (Hello / Wave): Open hand waving horizontally side-to-side
 *   - "Tôi tên là" (My name is): Thumb + Index + Middle extended
 *   - "Xin lỗi" (Sorry / Circular rub): Closed fist rubbing in circular motion over chest
 *   - "Cảm ơn" (Thank you): Flat open hand moving from chin forward and downward
 *   - "Tôi yêu bạn" (I Love You / ILY sign): Thumb + Index + Pinky extended
 *   - "Không" (No / Finger shake): Index finger waving side-to-side
 *   - "Tuyệt vời" (Good / Thumbs Up): Thumb pointing upright with fist
 */
class ActionRecognizer {
  constructor() {
    /**
     * Sliding window history of recent frames.
     * Keeps approximately 30 frames (~1.0s at 30 FPS).
     * @type {Array<Object>}
     */
    this.history = [];
    this.maxHistoryFrames = 35;
    this.maxHistoryAgeMs = 1500;

    /** Cooldown timer to prevent repeating the same action too rapidly */
    this.lastTriggeredAction = null;
    this.lastTriggeredTime = 0;
    this.cooldownDurationMs = 2000; // 2 seconds between automatic confirmations

    /** Metadata catalog for all conversational actions */
    this.ACTION_METADATA = {
      XIN_CHAO: {
        id: 'XIN_CHAO',
        textVi: 'Xin chào!',
        textEn: 'Hello!',
        emoji: '👋',
        type: 'dynamic',
        description: 'Vẫy tay chào (Trained Action AI)'
      },
      TOI_TEN_LA: {
        id: 'TOI_TEN_LA',
        textVi: 'Tôi tên là',
        textEn: 'My name is',
        emoji: '🪪',
        type: 'static',
        description: 'Giới thiệu tên (Trained Action AI)'
      },
      XIN_LOI: {
        id: 'XIN_LOI',
        textVi: 'Xin lỗi!',
        textEn: 'Sorry!',
        emoji: '🙏',
        type: 'dynamic',
        description: 'Nắm tay xoa tròn (Trained Action AI)'
      },
      CAM_ON: {
        id: 'CAM_ON',
        textVi: 'Cảm ơn!',
        textEn: 'Thank you!',
        emoji: '💖',
        type: 'dynamic',
        description: 'Đưa tay từ cằm ra trước (Trained Action AI)'
      },
      TOI_YEU_BAN: {
        id: 'TOI_YEU_BAN',
        textVi: 'Tôi yêu bạn!',
        textEn: 'I love you!',
        emoji: '🤟',
        type: 'static',
        description: 'Ký hiệu ILY (Trained Action AI)'
      },
      KHONG: {
        id: 'KHONG',
        textVi: 'Không!',
        textEn: 'No!',
        emoji: '☝️',
        type: 'dynamic',
        description: 'Lắc ngón trỏ (Trained Action AI)'
      },
      TUYET_VOI: {
        id: 'TUYET_VOI',
        textVi: 'Tuyệt vời!',
        textEn: 'Great / Like!',
        emoji: '👍',
        type: 'static',
        description: 'Ngón cái giơ lên (Trained Action AI)'
      },
      HOA_BINH: {
        id: 'HOA_BINH',
        textVi: 'Chúc mừng / Vui vẻ!',
        textEn: 'Peace / Victory!',
        emoji: '✌️',
        type: 'static',
        description: 'Chữ V hòa bình (Trained Action AI)'
      },
      DUNG_LAI: {
        id: 'DUNG_LAI',
        textVi: 'Dừng lại!',
        textEn: 'Stop!',
        emoji: '✋',
        type: 'static',
        description: 'Giơ bàn tay mở, giữ yên (Stop)'
      },
      TAM_BIET: {
        id: 'TAM_BIET',
        textVi: 'Tạm biệt!',
        textEn: 'Goodbye!',
        emoji: '🫡',
        type: 'dynamic',
        description: 'Bàn tay mở vẫy lên xuống (Goodbye)'
      },
      VANG_DA: {
        id: 'VANG_DA',
        textVi: 'Vâng / Đồng ý',
        textEn: 'Yes / Agree',
        emoji: '✊',
        type: 'dynamic',
        description: 'Nắm tay gật lên xuống (Yes)'
      },
      LAM_ON: {
        id: 'LAM_ON',
        textVi: 'Làm ơn',
        textEn: 'Please',
        emoji: '🥺',
        type: 'dynamic',
        description: 'Bàn tay mở xoa tròn (Please)'
      },
      GOI_DIEN: {
        id: 'GOI_DIEN',
        textVi: 'Gọi điện cho tôi',
        textEn: 'Call me',
        emoji: '🤙',
        type: 'dynamic',
        description: 'Ngón cái + út duỗi, lắc nhẹ (Call me)'
      },
      TUYET_DINH: {
        id: 'TUYET_DINH',
        textVi: 'Tuyệt đỉnh!',
        textEn: 'Awesome!',
        emoji: '🤘',
        type: 'static',
        description: 'Trỏ + út duỗi, cái gập (Rock on)'
      }
    };

    /** Stability tracking for the trained sequence model (see js/signModel.js) */
    this.aiCandidate = null;
    this.aiStreak = 0;

    /** Gating thresholds for trained-model predictions */
    this.AI_MIN_PROB = 0.85;       // smoothed probability
    this.AI_MIN_MARGIN = 0.35;     // gap to the 2nd best class
    this.AI_STATIC_STREAK = 4;     // consecutive frames for static actions
    this.AI_DYNAMIC_STREAK = 3;    // consecutive frames for dynamic actions
    this.AI_MIN_MOTION = 0.6;      // min path length (hand-scale units) for dynamic actions
    this.AI_MIN_COVERAGE_MS = 700; // dynamic actions need enough observed history
  }

  /**
   * Run the trained sequence model and apply stability / motion gating.
   * Returns an action descriptor, or null.
   *
   * @param {Array<{x:number,y:number,z:number}>} landmarks
   * @returns {Object|null}
   */
  predictWithTrainedModel(landmarks) {
    if (typeof signModel === 'undefined' || !signModel.isReady()) return null;
    const r = signModel.update(landmarks);
    if (!r) return null;

    const label = r.label;
    const isAction = label && label.length > 1 && label !== '_NONE_';
    const passes =
      isAction && r.prob >= this.AI_MIN_PROB && r.margin >= this.AI_MIN_MARGIN;

    if (!passes) {
      this.aiCandidate = null;
      this.aiStreak = 0;
      return null;
    }

    if (this.aiCandidate === label) {
      this.aiStreak++;
    } else {
      this.aiCandidate = label;
      this.aiStreak = 1;
    }

    const type = signModel.typeOf(label);
    if (type === 'dynamic') {
      if (r.motion < this.AI_MIN_MOTION || r.coverageMs < this.AI_MIN_COVERAGE_MS) return null;
      if (this.aiStreak < this.AI_DYNAMIC_STREAK) return null;
    } else if (this.aiStreak < this.AI_STATIC_STREAK) {
      return null;
    }

    const meta = this.ACTION_METADATA[label] || {
      id: label,
      textVi: label.replace(/_/g, ' '),
      textEn: label.replace(/_/g, ' '),
      emoji: '✨',
      description: `Hành động đã train (${label})`
    };

    return {
      ...meta,
      type: type === 'dynamic' ? 'dynamic' : 'static',
      confidence: Math.min(0.99, Number(r.prob.toFixed(2)))
    };
  }

  /**
   * Whether the model is confident the hand is currently doing "nothing"
   * (the `_NONE_` class) or a trained letter — used to suppress heuristics.
   */
  modelSaysNotAnAction() {
    if (typeof signModel === 'undefined' || !signModel.isReady()) return false;
    const r = signModel.lastResult;
    if (!r) return false;
    return (r.label === '_NONE_' || r.label.length === 1) && r.prob >= 0.6;
  }

  /**
   * Check whether a specific action ID was trained in the loaded AI model.
   * When an action is trained, we rely on the AI model instead of hard-coded rules.
   *
   * @param {string} actionId
   * @returns {boolean}
   */
  isActionTrainedInModel(actionId) {
    return typeof signModel !== 'undefined' && signModel.hasLabel(actionId);
  }

  /**
   * Reset the frame history (e.g. when hand leaves the camera frame).
   */
  reset() {
    this.history = [];
    this.aiCandidate = null;
    this.aiStreak = 0;
    if (typeof signModel !== 'undefined') signModel.reset();
  }

  /**
   * Push a new frame into the motion history buffer.
   *
   * @param {Array<{x:number, y:number, z:number}>} landmarks - 21 hand landmarks
   * @param {Object} features - Geometric features extracted from gestureClassifier
   * @param {number} [timestamp] - Current timestamp in ms (defaults to Date.now())
   */
  addFrame(landmarks, features, timestamp) {
    if (!landmarks || landmarks.length !== 21) {
      this.reset();
      return null;
    }

    const now = typeof timestamp === 'number' ? timestamp : Date.now();
    const wrist = landmarks[0];
    const middleMcp = landmarks[9];
    const indexTip = landmarks[8];
    const thumbTip = landmarks[4];

    // Compute hand scale (wrist to middle_mcp distance) to normalize movements
    const handScale = Math.sqrt(
      Math.pow(middleMcp.x - wrist.x, 2) + Math.pow(middleMcp.y - wrist.y, 2)
    ) || 0.15;

    // Store frame data
    const frameData = {
      timestamp: now,
      wrist: { x: wrist.x, y: wrist.y, z: wrist.z || 0 },
      middleMcp: { x: middleMcp.x, y: middleMcp.y, z: middleMcp.z || 0 },
      indexTip: { x: indexTip.x, y: indexTip.y, z: indexTip.z || 0 },
      thumbTip: { x: thumbTip.x, y: thumbTip.y, z: thumbTip.z || 0 },
      handScale,
      features,
      landmarks
    };

    this.history.push(frameData);

    // Prune old frames by count and age
    while (
      this.history.length > this.maxHistoryFrames ||
      (this.history.length > 0 &&
        now - this.history[0].timestamp > this.maxHistoryAgeMs)
    ) {
      this.history.shift();
    }

    // Attempt to recognize action from the accumulated motion
    return this.detectAction(now);
  }

  /**
   * Evaluate the frame buffer to check if any known sign action is occurring.
   *
   * @param {number} now - Current timestamp in ms
   * @returns {Object|null} Recognised action descriptor or null
   */
  detectAction(now) {
    // ── Check 0: Trained Spatio-Temporal sequence model (Highest Priority) ──
    const latest = this.history[this.history.length - 1];
    let modelRejects = false;
    if (latest) {
      const aiAction = this.predictWithTrainedModel(latest.landmarks);
      if (aiAction) {
        return aiAction;
      }
      // Model is confident this is "no sign" / a letter -> don't let heuristics guess
      modelRejects = this.modelSaysNotAnAction();
    }

    // ── Extended vocabulary (rule-based, only for words NOT trained in model) ──
    // Dynamic words need deliberate motion so they are safe even when the model
    // thinks the hand is idle; static words are suppressed when the model objects
    // so they never steal a fingerspelled letter.
    const extended = this.detectExtendedWords(modelRejects);
    if (extended) return extended;

    if (modelRejects) {
      return null;
    }

    // ── Check 1: Fallback Dynamic Actions (Only for actions NOT yet trained in model) ──
    if (this.history.length >= 12) {
      if (!this.isActionTrainedInModel('XIN_CHAO')) {
        const waveMatch = this.checkWaveGesture();
        if (waveMatch) return waveMatch;
      }

      if (!this.isActionTrainedInModel('XIN_LOI')) {
        const sorryMatch = this.checkSorryGesture();
        if (sorryMatch) return sorryMatch;
      }

      if (!this.isActionTrainedInModel('CAM_ON')) {
        const thanksMatch = this.checkThankYouGesture();
        if (thanksMatch) return thanksMatch;
      }

      if (!this.isActionTrainedInModel('KHONG')) {
        const noMatch = this.checkNoShakeGesture();
        if (noMatch) return noMatch;
      }
    }

    // ── Check 2: Static / Posed Word Signs (Requires stable posture of at least 5 frames) ──
    const staticMatch = this.checkStaticWordGestures(this.history);
    if (staticMatch) {
      return staticMatch;
    }

    return null;
  }

  /**
   * Run the extended-vocabulary detectors (Tạm biệt, Vâng, Làm ơn, Gọi điện,
   * Dừng lại, Tuyệt đỉnh).
   *
   * @param {boolean} modelRejects - trained model says "idle / letter"
   * @returns {Object|null}
   */
  detectExtendedWords(modelRejects) {
    const trained = (id) => this.isActionTrainedInModel(id);

    if (this.history.length >= 12) {
      // Circular open-hand motion must be tested before the horizontal wave.
      if (!trained('LAM_ON')) {
        const m = this.checkPleaseGesture();
        if (m) return m;
      }
      if (!trained('TAM_BIET')) {
        const m = this.checkGoodbyeGesture();
        if (m) return m;
      }
      if (!trained('VANG_DA')) {
        const m = this.checkYesNodGesture();
        if (m) return m;
      }
      if (!trained('GOI_DIEN')) {
        const m = this.checkCallMeGesture();
        if (m) return m;
      }
    }

    if (!modelRejects) {
      const m = this.checkExtendedStaticWords(this.history);
      if (m) return m;
    }
    return null;
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // Dynamic Gestures Detectors
  // ═══════════════════════════════════════════════════════════════════════════

  /**
   * "Xin chào" (Hello / Wave):
   * Open hand (4-5 fingers extended) waving side-to-side horizontally.
   */
  checkWaveGesture() {
    const recent = this.history.slice(-20);
    if (recent.length < 12) return null;

    // Verify open hand posture in recent frames
    const openHandCount = recent.filter((f) => {
      const ext = f.features.fingersExtended;
      // Index, Middle, Ring, Pinky should mostly be extended
      const count = ext.filter(Boolean).length;
      return count >= 4;
    }).length;

    if (openHandCount / recent.length < 0.7) {
      return null;
    }

    // Check horizontal oscillatory motion on wrist/middleMcp
    const xs = recent.map((f) => f.middleMcp.x);
    const avgScale =
      recent.reduce((acc, f) => acc + f.handScale, 0) / recent.length;

    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const rangeX = (maxX - minX) / avgScale;

    // Sufficient amplitude required (at least ~25% of hand scale)
    if (rangeX < 0.25) return null;

    // Horizontal motion must dominate (vertical waving is "Tạm biệt")
    const ysW = recent.map((f) => f.middleMcp.y);
    const rangeY = (Math.max(...ysW) - Math.min(...ysW)) / avgScale;
    if (rangeY > rangeX * 0.8) return null;

    // Count direction reversals on X (require at least 3 to confirm intentional waving)
    const reversals = this.countDirectionReversals(xs);
    if (reversals >= 3) {
      return {
        id: 'XIN_CHAO',
        textVi: 'Xin chào!',
        textEn: 'Hello!',
        emoji: '👋',
        type: 'dynamic',
        confidence: Math.min(0.96, 0.82 + reversals * 0.04),
        description: 'Vẫy tay chào (Hello Wave)'
      };
    }

    return null;
  }

  /**
   * "Xin lỗi" (Sorry / Circular rub):
   * Closed fist rubbing in circular motions in front of chest.
   */
  checkSorryGesture() {
    const recent = this.history.slice(-25);
    if (recent.length < 16) return null;

    // Verify fist posture in recent frames (extendedCount <= 1)
    const fistCount = recent.filter((f) => {
      const ext = f.features.fingersExtended;
      return ext.filter(Boolean).length <= 1;
    }).length;

    if (fistCount / recent.length < 0.7) {
      return null;
    }

    // Trajectory of middleMcp / wrist
    const xs = recent.map((f) => f.middleMcp.x);
    const ys = recent.map((f) => f.middleMcp.y);

    const avgScale =
      recent.reduce((acc, f) => acc + f.handScale, 0) / recent.length;

    const spanX = (Math.max(...xs) - Math.min(...xs)) / avgScale;
    const spanY = (Math.max(...ys) - Math.min(...ys)) / avgScale;

    // Must have movement in BOTH X and Y dimensions (circular/elliptical)
    if (spanX < 0.2 || spanY < 0.2) return null;

    // Circularity check: calculate centroid and angles from center
    const centerX = xs.reduce((a, b) => a + b, 0) / xs.length;
    const centerY = ys.reduce((a, b) => a + b, 0) / ys.length;

    let cumulativeAngle = 0;
    let prevAngle = null;

    for (let i = 0; i < xs.length; i++) {
      const angle = Math.atan2(ys[i] - centerY, xs[i] - centerX);
      if (prevAngle !== null) {
        let diff = angle - prevAngle;
        // Normalize diff to [-PI, PI]
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        cumulativeAngle += diff;
      }
      prevAngle = angle;
    }

    // At least ~270 degrees (1.5 * PI) of continuous rotation
    if (Math.abs(cumulativeAngle) >= 1.6 * Math.PI) {
      return {
        id: 'XIN_LOI',
        textVi: 'Xin lỗi!',
        textEn: 'Sorry!',
        emoji: '🙏',
        type: 'dynamic',
        confidence: 0.9,
        description: 'Nắm tay xoa tròn trước ngực (Sorry Rub)'
      };
    }

    return null;
  }

  /**
   * "Cảm ơn" (Thank you):
   * Flat hand moving from chin forward and downward.
   */
  checkThankYouGesture() {
    const recent = this.history.slice(-18);
    if (recent.length < 10) return null;

    // Verify flat open hand
    const flatCount = recent.filter((f) => {
      const ext = f.features.fingersExtended;
      return ext[1] && ext[2] && ext[3] && ext[4]; // 4 main fingers extended
    }).length;

    if (flatCount / recent.length < 0.7) return null;

    const first = recent[0];
    const last = recent[recent.length - 1];

    // Downward movement: last.y > first.y (y increases downward in image)
    const dy = (last.middleMcp.y - first.middleMcp.y) / first.handScale;
    // Approaching camera: scale increases
    const scaleRatio = last.handScale / first.handScale;

    if (dy > 0.35 && scaleRatio > 1.05) {
      return {
        id: 'CAM_ON',
        textVi: 'Cảm ơn!',
        textEn: 'Thank you!',
        emoji: '💖',
        type: 'dynamic',
        confidence: 0.86,
        description: 'Đưa tay từ cằm ra trước (Thank you)'
      };
    }

    return null;
  }

  /**
   * "Không" (No / Finger Shake):
   * Only index finger extended, shaking side-to-side.
   */
  checkNoShakeGesture() {
    const recent = this.history.slice(-18);
    if (recent.length < 10) return null;

    // Verify only index finger extended
    const indexOnlyCount = recent.filter((f) => {
      const [thumb, index, middle, ring, pinky] = f.features.fingersExtended;
      return index && !middle && !ring && !pinky;
    }).length;

    if (indexOnlyCount / recent.length < 0.7) return null;

    const xs = recent.map((f) => f.indexTip.x);
    const avgScale =
      recent.reduce((acc, f) => acc + f.handScale, 0) / recent.length;

    const spanX = (Math.max(...xs) - Math.min(...xs)) / avgScale;
    if (spanX < 0.2) return null;

    const reversals = this.countDirectionReversals(xs);
    if (reversals >= 3) {
      return {
        id: 'KHONG',
        textVi: 'Không!',
        textEn: 'No!',
        emoji: '☝️',
        type: 'dynamic',
        confidence: 0.9,
        description: 'Lắc ngón trỏ (No Shake)'
      };
    }

    return null;
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // Extended Vocabulary Detectors
  // ═══════════════════════════════════════════════════════════════════════════

  /**
   * Shared motion statistics for a window of recent frames.
   * Spans are normalised by hand scale.
   */
  motionStats(recent) {
    const xs = recent.map((f) => f.middleMcp.x);
    const ys = recent.map((f) => f.middleMcp.y);
    const avgScale = recent.reduce((a, f) => a + f.handScale, 0) / recent.length;
    return {
      xs,
      ys,
      spanX: (Math.max(...xs) - Math.min(...xs)) / avgScale,
      spanY: (Math.max(...ys) - Math.min(...ys)) / avgScale,
      avgScale
    };
  }

  /** Fraction of frames in `recent` for which predicate(fingersExtended) is true. */
  postureRatio(recent, predicate) {
    return recent.filter((f) => predicate(f.features.fingersExtended)).length / recent.length;
  }

  /** Total signed rotation (radians) of a 2D path around its centroid. */
  cumulativeRotation(xs, ys) {
    const cx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const cy = ys.reduce((a, b) => a + b, 0) / ys.length;
    let total = 0;
    let prev = null;
    for (let i = 0; i < xs.length; i++) {
      const a = Math.atan2(ys[i] - cy, xs[i] - cx);
      if (prev !== null) {
        let d = a - prev;
        while (d > Math.PI) d -= 2 * Math.PI;
        while (d < -Math.PI) d += 2 * Math.PI;
        total += d;
      }
      prev = a;
    }
    return total;
  }

  /** "Làm ơn" (Please): open flat hand rubbing in a circle. */
  checkPleaseGesture() {
    const recent = this.history.slice(-25);
    if (recent.length < 16) return null;
    if (this.postureRatio(recent, (e) => e[1] && e[2] && e[3] && e[4]) < 0.7) return null;

    const { xs, ys, spanX, spanY } = this.motionStats(recent);
    if (spanX < 0.25 || spanY < 0.25) return null;
    // Roughly round, not a line
    const ratio = Math.min(spanX, spanY) / Math.max(spanX, spanY);
    if (ratio < 0.45) return null;

    if (Math.abs(this.cumulativeRotation(xs, ys)) >= 1.6 * Math.PI) {
      return { ...this.ACTION_METADATA.LAM_ON, type: 'dynamic', confidence: 0.89 };
    }
    return null;
  }

  /** "Tạm biệt" (Goodbye): open hand waving UP and DOWN. */
  checkGoodbyeGesture() {
    const recent = this.history.slice(-20);
    if (recent.length < 12) return null;
    if (this.postureRatio(recent, (e) => e.filter(Boolean).length >= 4) < 0.7) return null;

    const { ys, spanX, spanY } = this.motionStats(recent);
    if (spanY < 0.25) return null;
    // Vertical must dominate (horizontal is "Xin chào")
    if (spanX > spanY * 0.8) return null;

    const reversals = this.countDirectionReversals(ys);
    if (reversals >= 3) {
      return {
        ...this.ACTION_METADATA.TAM_BIET,
        type: 'dynamic',
        confidence: Math.min(0.95, 0.82 + reversals * 0.04)
      };
    }
    return null;
  }

  /** "Vâng / Đồng ý" (Yes): closed fist nodding up and down. */
  checkYesNodGesture() {
    const recent = this.history.slice(-20);
    if (recent.length < 12) return null;
    if (this.postureRatio(recent, (e) => e.filter(Boolean).length <= 1) < 0.7) return null;

    const { ys, spanX, spanY } = this.motionStats(recent);
    if (spanY < 0.2) return null;
    // Nodding is vertical; a circle (Xin lỗi) has comparable X span.
    if (spanX > spanY * 0.6) return null;

    const reversals = this.countDirectionReversals(ys);
    if (reversals >= 3) {
      return {
        ...this.ACTION_METADATA.VANG_DA,
        type: 'dynamic',
        confidence: Math.min(0.94, 0.82 + reversals * 0.03)
      };
    }
    return null;
  }

  /** "Gọi điện cho tôi" (Call me): thumb + pinky extended, shaken. */
  checkCallMeGesture() {
    const recent = this.history.slice(-18);
    if (recent.length < 10) return null;
    const shape = (e) => e[0] && !e[1] && !e[2] && !e[3] && e[4];
    if (this.postureRatio(recent, shape) < 0.7) return null;

    const { xs, ys, spanX, spanY } = this.motionStats(recent);
    if (Math.max(spanX, spanY) < 0.2) return null;

    const rev = Math.max(this.countDirectionReversals(xs), this.countDirectionReversals(ys));
    if (rev >= 3) {
      return { ...this.ACTION_METADATA.GOI_DIEN, type: 'dynamic', confidence: 0.88 };
    }
    return null;
  }

  /**
   * Static extended words: "Dừng lại" (open palm held still) and
   * "Tuyệt đỉnh" (index + pinky, thumb folded).
   */
  checkExtendedStaticWords(frames) {
    if (!frames || frames.length < 6) return null;
    const recent = frames.slice(-6);
    const latest = recent[recent.length - 1];
    const { features } = latest;
    const curls = features.fingerCurls;

    const consistent = (pred) =>
      recent.filter((f) => pred(f.features.fingersExtended)).length / recent.length >= 0.8;

    // "Dừng lại": all 5 fingers open, spread, hand held still
    if (!this.isActionTrainedInModel('DUNG_LAI')) {
      const allOpen = (e) => e[0] && e[1] && e[2] && e[3] && e[4];
      if (consistent(allOpen)) {
        const { spanX, spanY } = this.motionStats(recent);
        const spread = features.fingerSpread;
        const spreadAvg = (spread[0] + spread[1] + spread[2]) / 3;
        if (spanX < 0.15 && spanY < 0.15 && spreadAvg > 0.3) {
          return { ...this.ACTION_METADATA.DUNG_LAI, type: 'static', confidence: 0.9 };
        }
      }
    }

    // "Tuyệt đỉnh": index + pinky up, middle/ring/thumb folded
    if (!this.isActionTrainedInModel('TUYET_DINH')) {
      const horns = (e) => !e[0] && e[1] && !e[2] && !e[3] && e[4];
      if (consistent(horns) && curls[2] > 0.5 && curls[3] > 0.5) {
        return { ...this.ACTION_METADATA.TUYET_DINH, type: 'static', confidence: 0.9 };
      }
    }

    return null;
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // Static / Posed Word Signs
  // ═══════════════════════════════════════════════════════════════════════════

  /**
   * Check static word gestures (ILY, Thumbs Up, Stop, Peace).
   * Verifies that the posture has been consistently held across recent frames.
   *
   * @param {Array<Object>} [frames] - Recent frame buffer
   * @returns {Object|null}
   */
  checkStaticWordGestures(frames) {
    const historyFrames = frames || this.history;
    if (!historyFrames || historyFrames.length < 5) return null;

    const recent = historyFrames.slice(-6);
    const latestFrame = recent[recent.length - 1];
    const { features, landmarks } = latestFrame;
    const [thumb, index, middle, ring, pinky] = features.fingersExtended;
    const curls = features.fingerCurls;

    // Helper: ensure gesture consistency across recent frames (at least 70% matching)
    const isConsistent = (predicate) => {
      const matches = recent.filter(predicate).length;
      return matches / recent.length >= 0.7;
    };

    // 1. "Tôi yêu bạn" (I Love You / ILY Sign)
    // Thumb + Index + Pinky extended, Middle & Ring curled
    if (!this.isActionTrainedInModel('TOI_YEU_BAN') && thumb && index && !middle && !ring && pinky) {
      const consistentILY = isConsistent((f) => {
        const [t, i, m, r, p] = f.features.fingersExtended;
        return t && i && !m && !r && p;
      });

      if (consistentILY && curls[2] > 0.5 && curls[3] > 0.5) {
        return {
          id: 'TOI_YEU_BAN',
          textVi: 'Tôi yêu bạn!',
          textEn: 'I love you!',
          emoji: '🤟',
          type: 'static',
          confidence: 0.95,
          description: 'Dấu hiệu ILY (I Love You)'
        };
      }
    }

    // 2. "Tuyệt vời / Thích" (Good / Thumbs Up)
    // Thumb pointing up, other 4 fingers curled > 0.65
    if (!this.isActionTrainedInModel('TUYET_VOI') && thumb && !index && !middle && !ring && !pinky) {
      const consistentThumbsUp = isConsistent((f) => {
        const [t, i, m, r, p] = f.features.fingersExtended;
        return t && !i && !m && !r && !p;
      });

      const thumbTip = landmarks[4];
      const thumbMcp = landmarks[2];
      // Thumb tip must be higher than thumb MCP (smaller y in image space)
      if (consistentThumbsUp && thumbTip.y < thumbMcp.y - 0.05) {
        return {
          id: 'TUYET_VOI',
          textVi: 'Tuyệt vời!',
          textEn: 'Great / Like!',
          emoji: '👍',
          type: 'static',
          confidence: 0.92,
          description: 'Ngón cái giơ lên (Thumbs Up)'
        };
      }
    }

    // 3. "Hòa bình / Chúc mừng" (Peace / Victory)
    // Index + Middle extended in V-shape, others curled
    if (!thumb && index && middle && !ring && !pinky) {
      const consistentPeace = isConsistent((f) => {
        const [t, i, m, r, p] = f.features.fingersExtended;
        return !t && i && m && !r && !p;
      });

      const spread = features.fingerSpread[0]; // spread between index & middle
      if (consistentPeace && spread > 0.04) {
        return {
          id: 'HOA_BINH',
          textVi: 'Chúc mừng / Vui vẻ!',
          textEn: 'Peace / Victory!',
          emoji: '✌️',
          type: 'static',
          confidence: 0.88,
          description: 'Chữ V hòa bình (Peace)'
        };
      }
    }

    // 4. "Tôi tên là" (My name is ...)
    // Thumb + Index + Middle extended (3 first fingers), Ring & Pinky curled
    if (!this.isActionTrainedInModel('TOI_TEN_LA') && thumb && index && middle && !ring && !pinky) {
      const consistentMyName = isConsistent((f) => {
        const [t, i, m, r, p] = f.features.fingersExtended;
        return t && i && m && !r && !p;
      });

      if (consistentMyName && curls[3] > 0.45 && curls[4] > 0.45) {
        return {
          id: 'TOI_TEN_LA',
          textVi: 'Tôi tên là',
          textEn: 'My name is',
          emoji: '🪪',
          type: 'static',
          confidence: 0.93,
          description: 'Giơ 3 ngón: Cái + Trỏ + Giữa (Tôi tên là)'
        };
      }
    }

    return null;
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // Helper Math
  // ═══════════════════════════════════════════════════════════════════════════

  /**
   * Count how many times a 1D series changes its direction of motion.
   * Smooths minor noise by requiring a minimum threshold.
   *
   * @param {number[]} values
   * @returns {number}
   */
  countDirectionReversals(values) {
    if (values.length < 5) return 0;

    let reversals = 0;
    let prevSlope = 0;
    const threshold = 0.002;

    for (let i = 1; i < values.length; i++) {
      const diff = values[i] - values[i - 1];
      if (Math.abs(diff) < threshold) continue;

      const currentSlope = Math.sign(diff);
      if (prevSlope !== 0 && currentSlope !== prevSlope) {
        reversals++;
      }
      prevSlope = currentSlope;
    }

    return reversals;
  }

  /**
   * Check if an action can be triggered now based on cooldown.
   *
   * @param {string} actionId
   * @param {number} timestamp
   * @returns {boolean}
   */
  canTrigger(actionId, timestamp = Date.now()) {
    if (
      this.lastTriggeredAction === actionId &&
      timestamp - this.lastTriggeredTime < this.cooldownDurationMs
    ) {
      return false;
    }
    return true;
  }

  /**
   * Mark action as triggered.
   *
   * @param {string} actionId
   * @param {number} timestamp
   */
  markTriggered(actionId, timestamp = Date.now()) {
    this.lastTriggeredAction = actionId;
    this.lastTriggeredTime = timestamp;
  }
}
