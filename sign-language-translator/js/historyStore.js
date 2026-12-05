/**
 * HistoryStore - Lưu lịch sử câu đã phát âm vào localStorage,
 * hỗ trợ xuất file .txt và xóa lịch sử.
 * Global class loaded via script tag (not ES module).
 */
class HistoryStore {
  /**
   * @param {Object} options
   * @param {string} options.key  – khóa localStorage
   * @param {number} options.max  – số câu tối đa được lưu
   */
  constructor(options = {}) {
    this.key = options.key || 'signai_history_v1';
    this.max = options.max || 20;
    this.items = this._load();
  }

  _load() {
    try {
      const raw = localStorage.getItem(this.key);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr)
        ? arr.filter((x) => x && typeof x.text === 'string').slice(0, this.max)
        : [];
    } catch (e) {
      return [];
    }
  }

  _save() {
    try {
      localStorage.setItem(this.key, JSON.stringify(this.items));
    } catch (e) {
      // Private mode hoặc hết dung lượng: bỏ qua
    }
  }

  /** Thêm một câu vào đầu danh sách (câu mới nhất ở trên). */
  add(text) {
    const clean = (text || '').trim();
    if (!clean) return;
    this.items.unshift({ text: clean, time: Date.now() });
    if (this.items.length > this.max) this.items.length = this.max;
    this._save();
  }

  /** @returns {{text: string, time: number}[]} */
  getAll() {
    return this.items.slice();
  }

  clear() {
    this.items = [];
    this._save();
  }

  /** Nội dung xuất ra file .txt (cũ nhất trước). */
  toText() {
    return this.items
      .slice()
      .reverse()
      .map((it) => `[${new Date(it.time).toLocaleString('vi-VN')}] ${it.text}`)
      .join('\n');
  }

  /** Tải lịch sử về máy dưới dạng .txt (UTF-8). */
  download(filename = 'lich-su-signai.txt') {
    if (this.items.length === 0) return false;
    const blob = new Blob(['\uFEFF' + this.toText()], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  }
}
