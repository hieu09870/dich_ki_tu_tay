/**
 * TextBuilder - Builds text from recognised gestures using hold-to-confirm logic.
 * Global class loaded via script tag (not ES module).
 *
 * A letter must be held steadily for `holdTime` milliseconds before it is
 * appended to the output text.  After confirmation a short cooldown prevents
 * the same frame from immediately triggering a second addition.
 */
class TextBuilder {
  /**
   * @param {Object}   options
   * @param {number}   options.holdTime          – ms to hold a sign before confirming (default 1500)
   * @param {number}   options.minConfidence     – minimum confidence to consider   (default 0.60)
   * @param {Function} options.onTextChange      – callback(text) when text changes
   * @param {Function} options.onLetterConfirmed – callback(letter) when a letter is confirmed
   * @param {Function} options.onHoldProgress    – callback(progress) progress 0-1 of hold timer
   */
  constructor(options = {}) {
    this.holdTime = options.holdTime || 1500;
    this.minConfidence = options.minConfidence || 0.60;
    this.onTextChange = options.onTextChange || (() => {});
    this.onLetterConfirmed = options.onLetterConfirmed || (() => {});
    this.onHoldProgress = options.onHoldProgress || (() => {});

    /** @type {string} The accumulated output text */
    this.text = '';

    /** @type {string|null} The letter currently being held */
    this.currentLetter = null;

    /** @type {number|null} Timestamp when the current letter hold started */
    this.holdStartTime = null;

    /** @type {string|null} The last letter that was confirmed */
    this.lastConfirmedLetter = null;

    /** @type {number} Timestamp until which new confirmations are blocked */
    this.cooldownUntil = 0;

    /** @type {number} Duration of the post-confirm cooldown in ms */
    this._cooldownDuration = 500;
  }

  /**
   * Called every frame with the latest recognition result.
   *
   * Hold-to-confirm algorithm:
   * 1. Ignore results with confidence below minConfidence.
   * 2. If the letter matches the one already being held:
   *      - If held long enough AND cooldown has elapsed → confirm the letter.
   *      - Otherwise report progress.
   * 3. If the letter changes → reset the hold timer to the new letter.
   * 4. If no letter is detected (null) → reset everything.
   * 5. After confirming, enter a 500 ms cooldown before accepting the next letter.
   *
   * @param {string|null} letter     – recognised letter or null
   * @param {number}      confidence – recognition confidence [0, 1]
   * @param {number}      timestamp  – current time in ms (defaults to Date.now())
   */
  update(letter, confidence, timestamp = Date.now()) {
    // --- No detection or low confidence → reset ---
    if (!letter || confidence < this.minConfidence) {
      this.currentLetter = null;
      this.holdStartTime = null;
      this.onHoldProgress(0);
      return;
    }

    // --- During cooldown → ignore ---
    if (timestamp < this.cooldownUntil) {
      this.onHoldProgress(0);
      return;
    }

    // --- Letter changed → restart the hold timer ---
    if (letter !== this.currentLetter) {
      this.currentLetter = letter;
      this.holdStartTime = timestamp;
      this.onHoldProgress(0);
      return;
    }

    // --- Same letter, check elapsed time ---
    const elapsed = timestamp - this.holdStartTime;
    const progress = Math.min(1, elapsed / this.holdTime);
    this.onHoldProgress(progress);

    if (progress >= 1) {
      // Confirm the letter
      this.text += letter;
      this.lastConfirmedLetter = letter;
      this.onLetterConfirmed(letter);
      this.onTextChange(this.text);

      // Enter cooldown and reset hold
      this.cooldownUntil = timestamp + this._cooldownDuration;
      this.currentLetter = null;
      this.holdStartTime = null;
      this.onHoldProgress(0);
    }
  }

  /**
   * Returns the full accumulated text.
   * @returns {string}
   */
  getText() {
    return this.text;
  }

  /**
   * Clear all text.
   */
  clear() {
    this.text = '';
    this.currentLetter = null;
    this.holdStartTime = null;
    this.onTextChange(this.text);
  }

  /**
   * Remove the last character from the text.
   */
  backspace() {
    this.text = this.text.slice(0, -1);
    this.onTextChange(this.text);
  }

  /**
   * Append a space to the text.
   */
  addSpace() {
    this.text += ' ';
    this.onTextChange(this.text);
  }

  /**
   * Append a single fingerspelled letter directly (without trailing space),
   * so consecutive letters form a name/word (e.g. "Tôi tên là NAM").
   *
   * @param {string} letter
   */
  addLetter(letter) {
    if (!letter) return;
    this.text += letter.trim();
    this.onTextChange(this.text);
  }

  /**
   * Append a whole word or phrase directly to the text.
   * Useful for dynamic actions and word-level gestures (e.g. "Xin chào!", "Tôi tên là").
   *
   * @param {string} word
   */
  addWord(word) {
    if (!word) return;
    const cleanWord = word.trim();
    if (!cleanWord) return;

    if (this.text.length > 0 && !this.text.endsWith(' ')) {
      this.text += ' ';
    }
    this.text += cleanWord + ' ';
    this.onTextChange(this.text);
  }

  /**
   * Returns the current hold progress as a number between 0 and 1.
   * @returns {number}
   */
  getHoldProgress() {
    if (!this.currentLetter || !this.holdStartTime) return 0;
    const elapsed = Date.now() - this.holdStartTime;
    return Math.min(1, elapsed / this.holdTime);
  }
}
