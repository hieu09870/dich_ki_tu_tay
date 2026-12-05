/**
 * SpeechManager - Text-to-Speech using the Web Speech API.
 * Global class loaded via script tag (not ES module).
 */
class SpeechManager {
  constructor() {
    /** @type {SpeechSynthesis} */
    this.synth = window.speechSynthesis;

    /** @type {SpeechSynthesisVoice|null} Currently selected voice */
    this.voice = null;

    /** @type {number} Speech rate (0.1 – 10, default 1.0) */
    this.rate = 1.0;

    /** @type {number} Speech pitch (0 – 2, default 1.0) */
    this.pitch = 1.0;

    /** @type {boolean} Whether the synth is currently speaking */
    this.isSpeaking = false;
  }

  /**
   * Get the list of available voices.
   *
   * The browser loads voices asynchronously, so this method waits for the
   * `voiceschanged` event if the list is not yet available.
   *
   * @returns {Promise<SpeechSynthesisVoice[]>}
   */
  async getVoices() {
    return new Promise((resolve) => {
      let voices = this.synth.getVoices();
      if (voices && voices.length > 0) {
        resolve(voices);
        return;
      }

      // Voices haven't loaded yet – wait for the event
      const onVoicesChanged = () => {
        voices = this.synth.getVoices();
        this.synth.removeEventListener('voiceschanged', onVoicesChanged);
        resolve(voices);
      };
      this.synth.addEventListener('voiceschanged', onVoicesChanged);
    });
  }

  /**
   * Set the active voice by its name string.
   *
   * @param {string} voiceName – the `name` property of a SpeechSynthesisVoice
   */
  setVoice(voiceName) {
    const voices = this.synth.getVoices();
    const match = voices.find((v) => v.name === voiceName);
    if (match) {
      this.voice = match;
    } else {
      console.warn('[SpeechManager] Voice not found:', voiceName);
    }
  }

  /**
   * Set speech rate.
   * @param {number} rate
   */
  setRate(rate) {
    this.rate = rate;
  }

  /**
   * Set speech pitch.
   * @param {number} pitch
   */
  setPitch(pitch) {
    this.pitch = pitch;
  }

  /**
   * Speak the given text.
   * Automatically detects Vietnamese or English text and applies the appropriate voice and language.
   *
   * @param {string} text
   * @param {string|null} preferredLang - Optional language code (e.g. 'vi-VN' or 'en-US')
   */
  speak(text, preferredLang = null) {
    if (!text.trim()) return;

    // Cancel any in-progress speech
    this.synth.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = this.rate;
    utterance.pitch = this.pitch;

    // Detect if text is Vietnamese (has Vietnamese diacritics or explicit lang)
    const isVietnamese =
      preferredLang === 'vi-VN' ||
      /[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/i.test(
        text
      );

    const allVoices = this.synth.getVoices();

    if (isVietnamese) {
      utterance.lang = 'vi-VN';
      // Search for an installed Vietnamese voice (e.g., Google Tiếng Việt, Microsoft An)
      const viVoice = allVoices.find(
        (v) => v.lang.startsWith('vi') || v.name.toLowerCase().includes('vietnam')
      );
      if (viVoice) {
        utterance.voice = viVoice;
      } else if (this.voice) {
        utterance.voice = this.voice;
      }
    } else {
      utterance.lang = preferredLang || (this.voice ? this.voice.lang : 'en-US');
      if (this.voice) {
        utterance.voice = this.voice;
      }
    }

    this.isSpeaking = true;

    utterance.onend = () => {
      this.isSpeaking = false;
    };
    utterance.onerror = () => {
      this.isSpeaking = false;
    };

    this.synth.speak(utterance);
  }

  /**
   * Immediately stop any current speech.
   */
  stop() {
    this.synth.cancel();
    this.isSpeaking = false;
  }

  /**
   * Populate a <select> element with the available voices.
   * Each <option> shows "voiceName (lang)" and its value is the voice name.
   *
   * @param {HTMLSelectElement} selectElement
   */
  async populateVoiceSelect(selectElement) {
    const voices = await this.getVoices();

    // Clear existing options
    selectElement.innerHTML = '';

    // Prefer English voices, but list all
    voices.forEach((voice) => {
      const option = document.createElement('option');
      option.value = voice.name;
      option.textContent = `${voice.name} (${voice.lang})`;

      // Mark the default voice
      if (voice.default) {
        option.textContent += ' — default';
        option.selected = true;
        this.voice = voice; // auto-select the default voice
      }

      selectElement.appendChild(option);
    });

    // Update selected voice when the user changes the dropdown
    selectElement.addEventListener('change', () => {
      this.setVoice(selectElement.value);
    });
  }
}
