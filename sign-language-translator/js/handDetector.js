/**
 * HandDetector - Wraps the MediaPipe Hands Solutions API for hand-landmark detection.
 * Global class loaded via script tag (not ES module).
 *
 * Expects the following globals (loaded from CDN before this script):
 *   Hands            – MediaPipe Hands solution
 *   Camera           – MediaPipe camera_utils (NOT used here, used in app.js)
 *   drawConnectors   – MediaPipe drawing_utils
 *   drawLandmarks    – MediaPipe drawing_utils
 *   HAND_CONNECTIONS – MediaPipe Hands constant
 */
class HandDetector {
  constructor() {
    /** @type {Hands|null} MediaPipe Hands instance */
    this.hands = null;

    /** @type {Object|null} Latest results from the model */
    this.results = null;

    /** @type {boolean} Whether the model has been initialised */
    this.isInitialized = false;

    /** @type {Function|null} User-supplied callback for new results */
    this.onResultsCallback = null;
  }

  /**
   * Initialise the MediaPipe Hands model.
   *
   * Configuration:
   *   maxNumHands          = 1
   *   modelComplexity      = 1
   *   minDetectionConfidence = 0.7
   *   minTrackingConfidence  = 0.5
   *
   * Model files are loaded from the jsDelivr CDN.
   *
   * @returns {Promise<void>} Resolves once the model is ready.
   */
  async initialize() {
    this.hands = new Hands({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });

    this.hands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5
    });

    // Internal results handler: cache results and forward to user callback
    this.hands.onResults((results) => {
      this.results = results;
      if (this.onResultsCallback) {
        this.onResultsCallback(results);
      }
    });

    // Send a blank frame to force model loading (warm-up)
    // Create a tiny off-screen canvas to act as a dummy frame
    const dummyCanvas = document.createElement('canvas');
    dummyCanvas.width = 1;
    dummyCanvas.height = 1;
    try {
      await this.hands.send({ image: dummyCanvas });
    } catch (_) {
      // Ignore errors from the dummy frame – the model is still loaded
    }

    this.isInitialized = true;
    console.log('[HandDetector] MediaPipe Hands initialised.');
  }

  /**
   * Register a callback that fires every time new results are available.
   *
   * @param {Function} callback – receives a single `results` object with:
   *   results.multiHandLandmarks  – Array of hands, each an array of 21 {x, y, z}
   *   results.multiHandedness     – Array of {label: 'Left'|'Right', score: number}
   *   results.image               – The input image
   */
  onResults(callback) {
    this.onResultsCallback = callback;
  }

  /**
   * Send a video frame to the model for processing.
   * Results are delivered asynchronously via the callback registered with onResults().
   *
   * @param {HTMLVideoElement} video – The video element to read a frame from.
   * @returns {Promise<void>}
   */
  async send(video) {
    if (this.hands) {
      await this.hands.send({ image: video });
    }
  }

  /**
   * Draw hand landmarks and connections onto a canvas.
   *
   * @param {CanvasRenderingContext2D} ctx       – 2-D rendering context
   * @param {Array<{x:number,y:number,z:number}>} landmarks – 21 normalised landmarks
   * @param {number} width  – canvas width  (used only for clearing)
   * @param {number} height – canvas height (used only for clearing)
   * @param {boolean} [isLocked=false] – whether recognition is currently in exit cooldown
   */
  drawHand(ctx, landmarks, width, height, isLocked = false) {
    // Clear the canvas before drawing
    ctx.clearRect(0, 0, width, height);

    // Dynamic color scheme: Amber/orange if waiting for exit, vibrant green/cyan if active
    const connectorColor = isLocked ? '#F59E0B' : '#00FF88';
    const landmarkColor = isLocked ? '#FBBF24' : '#FF0055';

    // Draw connections (bones)
    drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
      color: connectorColor,
      lineWidth: 3
    });

    // Draw landmark points
    drawLandmarks(ctx, landmarks, {
      color: landmarkColor,
      lineWidth: 1,
      radius: 3
    });
  }
}
