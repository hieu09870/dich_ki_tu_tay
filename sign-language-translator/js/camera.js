/**
 * CameraManager - Manages webcam access and video stream
 * Global class loaded via script tag (not ES module).
 *
 * Provides start/stop control over the user-facing camera.
 * Requests 640×480 resolution and prefers the user-facing (front) camera.
 */
class CameraManager {
  /**
   * @param {HTMLVideoElement} videoElement - The <video> element to attach the stream to.
   */
  constructor(videoElement) {
    this.video = videoElement;
    this.stream = null;
    this._isRunning = false;
  }

  /**
   * Start the webcam.
   * Requests 640×480 resolution with a user-facing camera preference.
   * Resolves once the video is actually playing so downstream code can
   * read videoWidth / videoHeight safely.
   *
   * @returns {Promise<void>}
   */
  async start() {
    try {
      // Request user-facing camera at 640×480
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        },
        audio: false
      });

      // Attach stream to the video element
      this.video.srcObject = this.stream;

      // Wait for the video to actually start playing before resolving
      await new Promise((resolve) => {
        this.video.onloadedmetadata = () => {
          // Set the element's width/height attributes to match the stream
          this.video.width = this.video.videoWidth;
          this.video.height = this.video.videoHeight;
          resolve();
        };
      });

      await this.video.play();
      this._isRunning = true;
    } catch (error) {
      this._isRunning = false;

      if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
        alert(
          'Camera access was denied. Please allow camera access in your browser settings and reload the page.'
        );
      } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
        alert('No camera found. Please connect a webcam and try again.');
      } else {
        alert('An error occurred while accessing the camera: ' + error.message);
      }

      console.error('[CameraManager] start() failed:', error);
      throw error;
    }
  }

  /**
   * Stop the webcam and release all resources.
   * Safe to call even if the camera was never started.
   */
  stop() {
    if (this.stream) {
      // Stop every track (video and potential audio)
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    if (this.video) {
      this.video.srcObject = null;
    }

    this._isRunning = false;
  }

  /**
   * Whether the camera is currently running.
   * @returns {boolean}
   */
  get isRunning() {
    return this._isRunning;
  }
}
