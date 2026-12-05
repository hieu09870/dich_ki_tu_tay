/**
 * SignLanguageApp - Main Application Controller
 * Global class loaded via script tag (not ES module).
 *
 * Coordinates:
 *   - CameraManager / MediaPipe Camera
 *   - HandDetector (MediaPipe Hands - 21 landmarks)
 *   - GestureClassifier (ASL geometry heuristics A-Z)
 *   - ActionRecognizer (Word & Phrase-level dynamic and static sign actions)
 *   - TextBuilder (Hold-to-confirm logic & word assembly)
 *   - SpeechManager (Web Speech API with Vietnamese/English auto-detection)
 *
 * Lifecycle & State Machine:
 *   - NO_HAND: No hand in frame.
 *   - HAND_SETTLING: Hand just entered frame, 450ms warm-up/settling buffer.
 *   - ACTIVE_TRACKING: Active recognition with hold-timer confirmation.
 *   - WAITING_FOR_HAND_EXIT: Once confirmed, locks until hand is removed from frame.
 */
class SignLanguageApp {
  constructor() {
    // ── DOM Elements ────────────────────────────────────────────────────────
    this.video = document.getElementById('video-element');
    this.canvas = document.getElementById('canvas-overlay');
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.cameraPlaceholder = document.getElementById('camera-placeholder');
    this.cameraExitBadge = document.getElementById('camera-exit-badge');

    this.outputText = document.getElementById('output-text');
    this.currentLetterEl = document.getElementById('current-letter');
    this.confidenceValue = document.getElementById('confidence-value');
    this.confidenceFill = document.getElementById('confidence-fill');
    this.holdProgressFill = document.getElementById('hold-progress-fill');

    this.btnStart = document.getElementById('btn-start');
    this.btnSpeak = document.getElementById('btn-speak');
    this.btnClear = document.getElementById('btn-clear');
    this.btnBackspace = document.getElementById('btn-backspace');
    this.btnSpace = document.getElementById('btn-space');

    this.statusText = document.getElementById('status-text');
    this.statusDot = document.getElementById('status-dot');
    this.handExitPrompt = document.getElementById('hand-exit-prompt');

    this.historyList = document.getElementById('history-list');
    this.historyStore = new HistoryStore({ max: 20 });
    this.btnHistoryExport = document.getElementById('btn-history-export');
    this.btnHistoryClear = document.getElementById('btn-history-clear');
    this.fpsCounter = document.getElementById('fps-counter');

    this.btnTheme = document.getElementById('btn-theme');
    this.btnSettingsToggle = document.getElementById('btn-settings-toggle');
    this.settingsToggleInner = document.getElementById('settings-toggle-inner');
    this.settingsPanel = document.getElementById('settings-panel');
    this.voiceSelect = document.getElementById('voice-select');

    this.loadingOverlay = document.getElementById('loading-overlay');

    // Action & Mode controls
    this.modeButtons = document.querySelectorAll('.mode-btn');
    this.chkAutoSpeak = document.getElementById('chk-auto-speak');
    this.langSelect = document.getElementById('lang-select');
    this.chkRequireExit = document.getElementById('chk-require-exit');
    this.selectHoldTime = document.getElementById('select-hold-time');

    // New UI v2.0 elements
    this.cameraLiveDot = document.getElementById('camera-live-dot');
    this.cameraFeedLabel = document.getElementById('camera-feed-label');
    this.charCounter = document.getElementById('char-counter');
    this.btnCopy = document.getElementById('btn-copy');
    this.guideTabs = document.querySelectorAll('.guide-tab');
    this.guidePanels = document.querySelectorAll('.guide-panel');

    // ── Modules ─────────────────────────────────────────────────────────────
    this.cameraManager = new CameraManager(this.video);
    this.detector = new HandDetector();
    this.classifier = new GestureClassifier();
    this.actionRecognizer = new ActionRecognizer();
    this.speech = new SpeechManager();

    this.holdTime = 1200; // Default hold time (1.2s)
    this.textBuilder = new TextBuilder({
      holdTime: this.holdTime,
      minConfidence: 0.65,
      onTextChange: (text) => this.updateOutputText(text)
    });

    // ── State Machine ───────────────────────────────────────────────────────
    this.isRunning = false;
    this.mpCamera = null;
    this.animationFrameId = null;

    // Hand lifecycle state: 'NO_HAND' | 'HAND_SETTLING' | 'ACTIVE_TRACKING' | 'WAITING_FOR_HAND_EXIT'
    this.handState = 'NO_HAND';
    this.handEnteredAt = 0;
    this.settleDurationMs = 450; // Grace period upon hand entrance
    this.emptyFramesCount = 0;
    this.requireHandExit = true; // User must withdraw hand before next sign
    this.lockedUntil = 0; // Auto-unlock failsafe timestamp

    // Hold confirmation candidate
    this.currentCandidate = null;
    this.lastConfirmedItem = null;

    // Operation mode: 'hybrid' | 'actions' | 'alphabet'
    this.currentMode = 'hybrid';
    this.autoSpeakAction = true;
    this.speechLang = 'vi-VN';

    // FPS calculation
    this.frameCount = 0;
    this.lastFpsTime = performance.now();
    this.fps = 0;

    // Audio context for haptic/audio confirmation beep
    this.audioCtx = null;
  }

  /**
   * Initialise the application.
   * Loads the AI model, populates speech voices, binds events, and hides loading overlay.
   */
  async initialize() {
    try {
      console.log('[SignLanguageApp] Initializing application...');

      // 1. Initialise HandDetector (MediaPipe Hands)
      await this.detector.initialize();
      this.detector.onResults((results) => this.onHandResults(results));

      // 2. Populate SpeechSynthesis Voices
      if (this.voiceSelect) {
        await this.speech.populateVoiceSelect(this.voiceSelect);
      }

      // 3. Bind UI & Keyboard Events
      this.bindEvents();

      // 4. Restore saved theme
      this.initTheme();

      // 5. Hide Loading Overlay
      if (this.loadingOverlay) {
        this.loadingOverlay.classList.add('hidden');
      }

      this.setStatus('Sẵn sàng. Nhấn "Start" để bắt đầu camera.', 'ready');
      console.log('[SignLanguageApp] Initialisation complete.');
    } catch (err) {
      console.error('[SignLanguageApp] Initialisation error:', err);
      if (this.loadingOverlay) {
        const title = this.loadingOverlay.querySelector('h2');
        const sub = this.loadingOverlay.querySelector('.loading-sub');
        if (title) title.textContent = 'Lỗi tải mô hình AI';
        if (sub) {
          sub.textContent =
            'Vui lòng kiểm tra kết nối mạng (cần thiết để nạp thư viện MediaPipe) và tải lại trang.';
        }
      }
      this.setStatus('Khởi động thất bại', 'error');
    }
  }

  /**
   * Bind DOM event listeners and keyboard shortcuts.
   */
  bindEvents() {
    // History: restore, export, clear
    this.restoreHistory();
    if (this.btnHistoryExport) {
      this.btnHistoryExport.addEventListener('click', () => {
        if (!this.historyStore.download()) {
          this.setStatus('Chưa có lịch sử để tải về.', 'ready');
        }
      });
    }
    if (this.btnHistoryClear) {
      this.btnHistoryClear.addEventListener('click', () => {
        if (this.historyStore.getAll().length === 0) return;
        if (window.confirm('Xóa toàn bộ lịch sử phát âm?')) this.clearHistory();
      });
    }

    // Start / Stop toggle
    if (this.btnStart) {
      this.btnStart.addEventListener('click', () => this.toggleCamera());
    }

    // Speak button
    if (this.btnSpeak) {
      this.btnSpeak.addEventListener('click', () => this.speakCurrentText());
    }

    // Clear button
    if (this.btnClear) {
      this.btnClear.addEventListener('click', () => {
        this.textBuilder.clear();
      });
    }

    // Backspace button
    if (this.btnBackspace) {
      this.btnBackspace.addEventListener('click', () => {
        this.textBuilder.backspace();
      });
    }

    // Space button
    if (this.btnSpace) {
      this.btnSpace.addEventListener('click', () => {
        this.textBuilder.addSpace();
      });
    }

    // Mode Selector pills
    if (this.modeButtons && this.modeButtons.length > 0) {
      this.modeButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.modeButtons.forEach((b) => b.classList.remove('active'));
          btn.classList.add('active');
          this.currentMode = btn.getAttribute('data-mode') || 'hybrid';
          this.resetHandCycle();
          this.setStatus(`Chế độ: ${btn.textContent.trim()}`, 'ready');
        });
      });
    }

    // Auto-speak on action toggle
    if (this.chkAutoSpeak) {
      this.autoSpeakAction = this.chkAutoSpeak.checked;
      this.chkAutoSpeak.addEventListener('change', (e) => {
        this.autoSpeakAction = e.target.checked;
      });
    }

    // Require hand exit toggle
    if (this.chkRequireExit) {
      this.requireHandExit = this.chkRequireExit.checked;
      this.chkRequireExit.addEventListener('change', (e) => {
        this.requireHandExit = e.target.checked;
      });
    }

    // Hold time selection
    if (this.selectHoldTime) {
      this.holdTime = parseInt(this.selectHoldTime.value, 10) || 1200;
      this.textBuilder.holdTime = this.holdTime;
      this.selectHoldTime.addEventListener('change', (e) => {
        this.holdTime = parseInt(e.target.value, 10) || 1200;
        this.textBuilder.holdTime = this.holdTime;
      });
    }

    // Speech language selection
    if (this.langSelect) {
      this.speechLang = this.langSelect.value;
      this.langSelect.addEventListener('change', (e) => {
        this.speechLang = e.target.value;
      });
    }

    // Manual click-to-unlock if user prefers clicking rather than withdrawing hand
    const unlockManually = () => {
      if (this.handState === 'WAITING_FOR_HAND_EXIT') {
        this.resetHandCycle();
        this.updateCurrentLetter('—', 0);
        this.updateHoldProgress(0);
        this.setStatus('🟢 Sẵn sàng! Hãy đưa tay vào khung hình để ra dấu.', 'ready');
      }
    };
    if (this.video) {
      this.video.addEventListener('click', unlockManually);
    }
    if (this.canvas) {
      this.canvas.addEventListener('click', unlockManually);
    }
    if (this.cameraExitBadge) {
      this.cameraExitBadge.addEventListener('click', unlockManually);
    }
    if (this.handExitPrompt) {
      this.handExitPrompt.addEventListener('click', unlockManually);
    }

    // Voice selection change
    if (this.voiceSelect) {
      this.voiceSelect.addEventListener('change', (e) => {
        this.speech.setVoice(e.target.value);
      });
    }

    // Settings accordion toggles
    const toggleSettings = () => {
      if (this.settingsPanel) {
        this.settingsPanel.classList.toggle('collapsed');
      }
    };
    if (this.btnSettingsToggle) {
      this.btnSettingsToggle.addEventListener('click', toggleSettings);
    }
    if (this.settingsToggleInner) {
      this.settingsToggleInner.addEventListener('click', toggleSettings);
    }

    // Theme toggle
    if (this.btnTheme) {
      this.btnTheme.addEventListener('click', () => this.toggleTheme());
    }

    // Guide dictionary tabs (Actions vs Alphabet)
    if (this.guideTabs && this.guideTabs.length > 0) {
      this.guideTabs.forEach((tab) => {
        tab.addEventListener('click', () => {
          this.guideTabs.forEach((t) => t.classList.remove('active'));
          this.guidePanels.forEach((p) => p.classList.remove('active'));
          tab.classList.add('active');
          const targetId = tab.getAttribute('data-tab');
          const targetPanel = document.getElementById(targetId);
          if (targetPanel) {
            targetPanel.classList.add('active');
          }
        });
      });
    }

    // Copy translated text button
    if (this.btnCopy) {
      this.btnCopy.addEventListener('click', async () => {
        const text = this.textBuilder.getText().trim();
        if (!text) return;
        try {
          await navigator.clipboard.writeText(text);
          const original = this.btnCopy.textContent;
          this.btnCopy.textContent = '✅ Đã chép';
          setTimeout(() => {
            if (this.btnCopy) this.btnCopy.textContent = original;
          }, 1500);
        } catch (_) {}
      });
    }

    // Global keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
        return;
      }

      if (e.key === 'Backspace') {
        e.preventDefault();
        this.textBuilder.backspace();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        this.textBuilder.clear();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        this.speakCurrentText();
      } else if (e.key === ' ' && !e.ctrlKey) {
        e.preventDefault();
        this.textBuilder.addSpace();
      }
    });

    // Window resize: keep canvas matching video dimensions
    window.addEventListener('resize', () => this.syncCanvasDimensions());
  }

  /**
   * Start or stop the camera stream.
   */
  async toggleCamera() {
    if (this.isRunning) {
      this.stop();
    } else {
      await this.start();
    }
  }

  /**
   * Start camera and gesture detection pipeline.
   */
  async start() {
    this.setStatus('Đang khởi động camera...', 'detecting');

    try {
      if (this.cameraPlaceholder) {
        this.cameraPlaceholder.classList.add('hidden');
      }

      // Check if MediaPipe Camera utility is available
      if (typeof Camera !== 'undefined') {
        this.mpCamera = new Camera(this.video, {
          onFrame: async () => {
            if (!this.isRunning) return;
            try {
              await this.detector.send(this.video);
            } catch (frameErr) {
              console.warn('[Camera] Frame send error:', frameErr);
            }
          },
          width: 640,
          height: 480
        });

        await this.mpCamera.start();
      } else {
        // Fallback: use CameraManager + requestAnimationFrame loop
        await this.cameraManager.start();
        this.runFallbackLoop();
      }

      this.syncCanvasDimensions();
      this.isRunning = true;
      this.resetHandCycle();

      // Update button UI & Live header
      if (this.btnStart) {
        this.btnStart.classList.add('active');
        this.btnStart.innerHTML = '<span class="btn-icon">⏹</span> Dừng Camera';
      }
      if (this.cameraLiveDot) {
        this.cameraLiveDot.classList.add('online');
      }
      if (this.cameraFeedLabel) {
        this.cameraFeedLabel.textContent = 'LIVE AI TRACKING';
      }

      this.setStatus('🟢 Sẵn sàng! Hãy đưa tay vào khung hình để ra dấu.', 'ready');
    } catch (err) {
      console.error('[SignLanguageApp] Failed to start camera:', err);
      this.setStatus('Lỗi camera', 'error');
      if (this.cameraPlaceholder) {
        this.cameraPlaceholder.classList.remove('hidden');
      }
    }
  }

  /**
   * Stop camera and processing pipeline.
   */
  stop() {
    this.isRunning = false;

    // Stop MediaPipe Camera utility if active
    if (this.mpCamera && typeof this.mpCamera.stop === 'function') {
      try {
        this.mpCamera.stop();
      } catch (_) {}
      this.mpCamera = null;
    }

    // Stop camera manager / media tracks
    this.cameraManager.stop();

    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    // Clear canvas
    if (this.ctx && this.canvas) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }

    // Restore placeholder and hide prompts
    if (this.cameraPlaceholder) {
      this.cameraPlaceholder.classList.remove('hidden');
    }
    this.hideExitPrompts();

    // Reset current detection UI
    this.resetHandCycle();
    this.updateCurrentLetter('—', 0);
    this.updateHoldProgress(0);

    // Update button UI & Live header
    if (this.btnStart) {
      this.btnStart.classList.remove('active');
      this.btnStart.innerHTML = '<span class="btn-icon">▶</span> Bắt đầu Camera';
    }
    if (this.cameraLiveDot) {
      this.cameraLiveDot.classList.remove('online');
    }
    if (this.cameraFeedLabel) {
      this.cameraFeedLabel.textContent = 'CAMERA STANDBY';
    }

    this.setStatus('Đã dừng camera. Nhấn "Bắt đầu Camera" để tiếp tục.', 'ready');
  }

  /**
   * Fallback frame processing loop for browsers without Camera utility.
   */
  runFallbackLoop() {
    const processFrame = async () => {
      if (!this.isRunning) return;

      if (this.video && this.video.readyState >= 2) {
        await this.detector.send(this.video);
      }
      this.animationFrameId = requestAnimationFrame(processFrame);
    };

    this.animationFrameId = requestAnimationFrame(processFrame);
  }

  /**
   * Reset candidate and hand cycle state.
   */
  resetHandCycle() {
    this.handState = 'NO_HAND';
    this.currentCandidate = null;
    this.emptyFramesCount = 0;
    this.actionRecognizer.reset();
    this.hideExitPrompts();
  }

  /**
   * Show exit prompt notifications.
   */
  showExitPrompts() {
    if (this.cameraExitBadge) {
      this.cameraExitBadge.classList.remove('hidden');
    }
    if (this.handExitPrompt) {
      this.handExitPrompt.classList.remove('hidden');
    }
  }

  /**
   * Hide exit prompt notifications.
   */
  hideExitPrompts() {
    if (this.cameraExitBadge) {
      this.cameraExitBadge.classList.add('hidden');
    }
    if (this.handExitPrompt) {
      this.handExitPrompt.classList.add('hidden');
    }
  }

  /**
   * Confirm an item (Action or Letter).
   *
   * @param {Object} item
   * @param {string} item.id
   * @param {'action'|'letter'} item.type
   * @param {string} item.text
   * @param {string|null} item.emoji
   * @param {number} item.confidence
   */
  confirmItem(item) {
    this.lastConfirmedItem = item;

    // 1. Add to text output
    if (item.type === 'action') {
      this.textBuilder.addWord(item.text);
      this.onActionConfirmed(item);

      // Auto-speak if enabled
      if (this.autoSpeakAction) {
        this.speech.speak(item.text, this.speechLang);
        this.addToHistory(item.text);
      }
    } else {
      // Letter (append without trailing space so spelling names forms a contiguous word)
      this.textBuilder.addLetter(item.text);
      this.onLetterConfirmed(item.text);
    }

    // 2. Display confirmed state prominently
    const displayLabel = item.emoji ? `${item.emoji} ${item.text}` : item.text;
    this.updateCurrentLetter(displayLabel, item.confidence);
    this.updateHoldProgress(1.0);

    // 3. Transition to WAITING_FOR_HAND_EXIT if required
    if (this.requireHandExit) {
      this.handState = 'WAITING_FOR_HAND_EXIT';
      this.lockedUntil = Date.now() + 2500; // Failsafe auto-unlock after 2.5s
      this.showExitPrompts();
      this.setStatus('✅ ĐÃ GHI NHẬN! Hãy rút tay ra khỏi khung hình để tiếp tục 👋➡️', 'active');
    } else {
      // Normal cooldown if exit is disabled
      this.handState = 'NO_HAND';
    }

    // 4. Reset candidate
    this.currentCandidate = null;
    this.actionRecognizer.reset();
  }

  /**
   * Callback fired by MediaPipe Hands when new landmarks are computed.
   * Core State Machine execution loop.
   *
   * @param {Object} results
   */
  onHandResults(results) {
    if (!this.isRunning) return;

    try {
      this.syncCanvasDimensions();
      const now = Date.now();

      const hasHand =
        results.multiHandLandmarks && results.multiHandLandmarks.length > 0;

      // ── CASE 1: NO HAND IN VIEW ─────────────────────────────────────────────
      if (!hasHand) {
        if (this.ctx && this.canvas) {
          this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        }

        // The moment hand leaves camera view: immediately unlock and reset ready state!
        this.resetHandCycle();
        this.updateCurrentLetter('—', 0);
        this.updateHoldProgress(0);
        this.setStatus('🟢 Sẵn sàng! Hãy đưa tay vào khung hình để ra dấu.', 'ready');

        this.updateFPS();
        return;
      }

      // ── CASE 2: HAND PRESENT ────────────────────────────────────────────────
      const landmarks = results.multiHandLandmarks[0];

      // 1. SUB-STATE: WAITING_FOR_HAND_EXIT (Locked until hand exits or 2.5s failsafe)
      if (this.handState === 'WAITING_FOR_HAND_EXIT') {
        // Draw hand with amber color so user sees tracking is active
        if (this.ctx && this.canvas) {
          this.detector.drawHand(
            this.ctx,
            landmarks,
            this.canvas.width,
            this.canvas.height,
            true // isLocked = true
          );
        }

        // Failsafe: if user keeps hand in frame for > 2.5s, auto-unlock so they never get stuck
        if (now > this.lockedUntil) {
          this.resetHandCycle();
          this.updateCurrentLetter('—', 0);
          this.updateHoldProgress(0);
          this.setStatus('🟢 Sẵn sàng! Đang nhận diện...', 'detecting');
        } else {
          this.showExitPrompts();
          this.setStatus('✅ ĐÃ GHI NHẬN! Hãy rút tay ra khỏi khung hình để tiếp tục 👋➡️', 'active');
          this.updateFPS();
          return; // Still waiting for exit
        }
      }

      // 2. Active tracking state
      this.handState = 'ACTIVE_TRACKING';
      this.hideExitPrompts();

      // Always draw landmarks on canvas so user gets visual feedback
      if (this.ctx && this.canvas) {
        this.detector.drawHand(
          this.ctx,
          landmarks,
          this.canvas.width,
          this.canvas.height,
          false
        );
      }

      const features = this.classifier.extractFeatures(landmarks);

      // ── A. Check Word Actions (hybrid or actions mode) ──────────────────────
      let detectedAction = null;
      if (this.currentMode === 'hybrid' || this.currentMode === 'actions') {
        detectedAction = this.actionRecognizer.addFrame(landmarks, features, now);
      }

      if (detectedAction && detectedAction.confidence >= 0.84) {
        const actionText =
          this.speechLang === 'vi-VN'
            ? detectedAction.textVi
            : detectedAction.textEn;

        if (detectedAction.type === 'dynamic') {
          // Dynamic action has completed its intentional trajectory
          this.confirmItem({
            id: detectedAction.id,
            type: 'action',
            text: actionText,
            emoji: detectedAction.emoji,
            confidence: detectedAction.confidence
          });
          this.updateFPS();
          return;
        } else {
          // Static action (e.g. ILY, Thumbs Up, Stop, Peace) -> Requires Hold Timer
          if (
            this.currentCandidate &&
            this.currentCandidate.id === detectedAction.id
          ) {
            const holdElapsed = now - this.currentCandidate.startTime;
            const progress = Math.min(1.0, holdElapsed / this.holdTime);
            this.updateHoldProgress(progress);
            this.updateCurrentLetter(
              `${detectedAction.emoji} ${actionText}`,
              detectedAction.confidence
            );

            if (progress >= 1.0) {
              this.confirmItem({
                id: detectedAction.id,
                type: 'action',
                text: actionText,
                emoji: detectedAction.emoji,
                confidence: detectedAction.confidence
              });
              this.updateFPS();
              return;
            }
          } else {
            // New static action candidate
            this.currentCandidate = {
              id: detectedAction.id,
              type: 'action',
              text: actionText,
              emoji: detectedAction.emoji,
              startTime: now,
              confidence: detectedAction.confidence
            };
            this.updateHoldProgress(0);
            this.updateCurrentLetter(
              `${detectedAction.emoji} ${actionText}`,
              detectedAction.confidence
            );
          }
          this.setStatus(`Hành động: ${actionText} (Giữ yên để xác nhận)`, 'active');
          this.updateFPS();
          return;
        }
      }

      // ── B. Check Fingerspelling Letters (hybrid or alphabet mode) ───────────
      if (this.currentMode !== 'actions') {
        const classification = this.classifier.matchGesture(features, landmarks);

        if (classification && classification.confidence >= 0.70) {
          if (
            this.currentCandidate &&
            this.currentCandidate.id === classification.letter
          ) {
            const holdElapsed = now - this.currentCandidate.startTime;
            const progress = Math.min(1.0, holdElapsed / this.holdTime);
            this.updateHoldProgress(progress);
            this.updateCurrentLetter(
              classification.letter,
              classification.confidence
            );

            if (progress >= 1.0) {
              this.confirmItem({
                id: classification.letter,
                type: 'letter',
                text: classification.letter,
                emoji: null,
                confidence: classification.confidence
              });
              this.updateFPS();
              return;
            }
          } else {
            // New letter candidate
            this.currentCandidate = {
              id: classification.letter,
              type: 'letter',
              text: classification.letter,
              emoji: null,
              startTime: now,
              confidence: classification.confidence
            };
            this.updateHoldProgress(0);
            this.updateCurrentLetter(
              classification.letter,
              classification.confidence
            );
          }
          this.setStatus(`Chữ cái: ${classification.letter} (Giữ yên để chốt)`, 'active');
          this.updateFPS();
          return;
        }
      }

      // ── C. No Stable Sign Detected ──────────────────────────────────────────
      this.currentCandidate = null;
      this.updateHoldProgress(0);
      this.updateCurrentLetter('—', 0);
      this.setStatus('Đã phát hiện tay. Hãy tạo hình ký hiệu và giữ yên...', 'detecting');
      this.updateFPS();
    } catch (err) {
      console.error('[SignLanguageApp] Frame processing error:', err);
    }
  }

  /**
   * Synchronise canvas dimensions to video element.
   */
  syncCanvasDimensions() {
    if (!this.video || !this.canvas) return;
    const w = this.video.videoWidth || 640;
    const h = this.video.videoHeight || 480;

    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  /**
   * Update the current letter and confidence UI.
   *
   * @param {string} text - Letter or action label
   * @param {number} confidence [0, 1]
   */
  updateCurrentLetter(text, confidence) {
    if (this.currentLetterEl) {
      this.currentLetterEl.textContent = text;
    }
    this.updateConfidence(confidence);
  }

  /**
   * Update confidence value display and meter bar.
   *
   * @param {number} confidence [0, 1]
   */
  updateConfidence(confidence) {
    const pct = Math.min(100, Math.max(0, Math.round((confidence || 0) * 100)));

    if (this.confidenceValue) {
      this.confidenceValue.textContent = `${pct}%`;
    }

    if (this.confidenceFill) {
      this.confidenceFill.style.width = `${pct}%`;

      if (pct >= 80) {
        this.confidenceFill.setAttribute('data-level', 'high');
      } else if (pct >= 50) {
        this.confidenceFill.setAttribute('data-level', 'medium');
      } else {
        this.confidenceFill.setAttribute('data-level', 'low');
      }
    }
  }

  /**
   * Update hold timer progress bar.
   *
   * @param {number} progress [0, 1]
   */
  updateHoldProgress(progress) {
    if (this.holdProgressFill) {
      const pct = Math.min(100, Math.max(0, Math.round((progress || 0) * 100)));
      this.holdProgressFill.style.width = `${pct}%`;
    }
  }

  /**
   * Update output text display with blinking cursor.
   *
   * @param {string} text
   */
  updateOutputText(text) {
    if (!this.outputText) return;

    const raw = text || '';
    const safeText = this.escapeHtml(raw);
    this.outputText.innerHTML = `${safeText}<span class="cursor"></span>`;
    this.outputText.scrollTop = this.outputText.scrollHeight;

    if (this.charCounter) {
      this.charCounter.textContent = `${raw.length} ký tự`;
    }
  }

  /**
   * Triggered when a letter is confirmed.
   *
   * @param {string} letter
   */
  onLetterConfirmed(letter) {
    if (this.currentLetterEl) {
      this.currentLetterEl.style.transform = 'scale(1.25)';
      this.currentLetterEl.style.borderColor = 'var(--accent-teal)';
      setTimeout(() => {
        if (this.currentLetterEl) {
          this.currentLetterEl.style.transform = '';
          this.currentLetterEl.style.borderColor = '';
        }
      }, 250);
    }

    this.playConfirmationTone();
  }

  /**
   * Triggered when a whole action / phrase is confirmed.
   *
   * @param {Object} action
   */
  onActionConfirmed(action) {
    if (this.currentLetterEl) {
      this.currentLetterEl.style.transform = 'scale(1.15)';
      this.currentLetterEl.style.borderColor = 'var(--accent-teal)';
      setTimeout(() => {
        if (this.currentLetterEl) {
          this.currentLetterEl.style.transform = '';
          this.currentLetterEl.style.borderColor = '';
        }
      }, 350);
    }

    this.playConfirmationTone();
  }

  /**
   * Play a pleasant sound upon letter/action confirmation using Web Audio API.
   */
  playConfirmationTone() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;

      if (!this.audioCtx) {
        this.audioCtx = new AudioCtx();
      }

      if (this.audioCtx.state === 'suspended') {
        this.audioCtx.resume();
      }

      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(587.33, this.audioCtx.currentTime); // D5
      osc.frequency.exponentialRampToValueAtTime(
        880,
        this.audioCtx.currentTime + 0.08
      ); // A5

      gain.gain.setValueAtTime(0.08, this.audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(
        0.001,
        this.audioCtx.currentTime + 0.1
      );

      osc.connect(gain);
      gain.connect(this.audioCtx.destination);

      osc.start();
      osc.stop(this.audioCtx.currentTime + 0.1);
    } catch (_) {
      // Audio autoplay policy or lack of support: silently ignore
    }
  }

  /**
   * Speak the currently translated text using Web Speech API.
   */
  speakCurrentText() {
    const text = this.textBuilder.getText().trim();
    if (!text) return;

    this.speech.speak(text, this.speechLang);
    this.addToHistory(text);
  }

  /**
   * Add a phrase to the history card.
   *
   * @param {string} text
   */
  addToHistory(text) {
    if (!this.historyList) return;
    this.historyStore.add(text);
    this._renderHistoryItem(text);
  }

  /** Vẽ một dòng lịch sử lên đầu danh sách. */
  _renderHistoryItem(text) {
    const emptyMsg = this.historyList.querySelector('.history-empty');
    if (emptyMsg) {
      emptyMsg.remove();
    }

    const li = document.createElement('li');
    li.textContent = text;
    li.title = 'Nhấn để phát âm lại câu này';
    li.addEventListener('click', () => {
      this.speech.speak(text, this.speechLang);
    });
    this.historyList.prepend(li);

    // Limit history to 20 entries
    while (this.historyList.children.length > 20) {
      this.historyList.removeChild(this.historyList.lastChild);
    }
  }

  /** Khôi phục lịch sử đã lưu khi mở lại trang. */
  restoreHistory() {
    if (!this.historyList) return;
    // getAll() mới nhất trước; prepend theo thứ tự cũ → mới để giữ đúng thứ tự
    this.historyStore.getAll().reverse().forEach((it) => this._renderHistoryItem(it.text));
  }

  /** Xóa lịch sử (cả giao diện lẫn localStorage). */
  clearHistory() {
    this.historyStore.clear();
    if (!this.historyList) return;
    this.historyList.innerHTML = '<li class="history-empty">Chưa có câu nào được phát âm</li>';
  }

  /**
   * Update FPS counter once per second.
   */
  updateFPS() {
    this.frameCount++;
    const now = performance.now();
    const elapsed = now - this.lastFpsTime;

    if (elapsed >= 1000) {
      this.fps = Math.round((this.frameCount * 1000) / elapsed);
      this.frameCount = 0;
      this.lastFpsTime = now;

      if (this.fpsCounter) {
        this.fpsCounter.textContent = `${this.fps} FPS`;
      }
    }
  }

  /**
   * Set status text and visual dot state.
   *
   * @param {string} message
   * @param {'ready'|'active'|'detecting'|'error'} state
   */
  setStatus(message, state = 'ready') {
    if (this.statusText) {
      this.statusText.textContent = message;
    }

    if (this.statusDot) {
      this.statusDot.className = 'status-dot';
      if (state === 'active') {
        this.statusDot.classList.add('active');
      } else if (state === 'detecting') {
        this.statusDot.classList.add('detecting');
      } else if (state === 'error') {
        this.statusDot.style.background = 'var(--danger)';
      } else {
        this.statusDot.style.background = '';
      }
    }
  }

  /**
   * Toggle between Dark and Light mode.
   */
  toggleTheme() {
    const isLight = document.body.classList.toggle('light-theme');
    localStorage.setItem('slt-theme', isLight ? 'light' : 'dark');

    if (this.btnTheme) {
      this.btnTheme.textContent = isLight ? '☀️' : '🌙';
    }
  }

  /**
   * Restore saved theme preference.
   */
  initTheme() {
    const saved = localStorage.getItem('slt-theme');
    if (saved === 'light') {
      document.body.classList.add('light-theme');
      if (this.btnTheme) {
        this.btnTheme.textContent = '☀️';
      }
    }
  }

  /**
   * Simple HTML escaping helper.
   *
   * @param {string} str
   * @returns {string}
   */
  escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  }
}

// ── Application Bootstrapper ────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  const app = new SignLanguageApp();
  window.app = app; // Expose on window for debugging/inspection
  await app.initialize();
});
