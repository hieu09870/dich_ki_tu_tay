/**
 * Kiểm thử ActionRecognizer bằng bàn tay giả lập (21 landmark).
 * Chạy: node tests/actionRecognizer.test.js
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ctx = { console, Math, Date };
vm.createContext(ctx);
['gestureClassifier.js', 'actionRecognizer.js'].forEach((f) => {
  const code = fs.readFileSync(path.join(__dirname, '..', 'js', f), 'utf8');
  vm.runInContext(code + `\nthis.${f.startsWith('gesture') ? 'GestureClassifier' : 'ActionRecognizer'} = ${f.startsWith('gesture') ? 'GestureClassifier' : 'ActionRecognizer'};`, ctx);
});
const classifier = new ctx.GestureClassifier();

/**
 * Tạo bàn tay hướng lên. ext = [thumb,index,middle,ring,pinky] (true = duỗi).
 * (ox, oy) là vị trí cổ tay.
 */
function makeHand(ext, ox = 0.5, oy = 0.8, spread = 0.07) {
  const P = [];
  const set = (i, x, y) => (P[i] = { x, y, z: 0 });
  set(0, ox, oy);
  // Thumb 1-4
  if (ext[0]) {
    set(1, ox - 0.05, oy - 0.04); set(2, ox - 0.09, oy - 0.08);
    set(3, ox - 0.13, oy - 0.11); set(4, ox - 0.17, oy - 0.14);
  } else {
    // Ngón cái gập vào lòng bàn tay (đầu ngón gần gốc ngón trỏ)
    set(1, ox - 0.03, oy - 0.05); set(2, ox - 0.035, oy - 0.10);
    set(3, ox - 0.03, oy - 0.14); set(4, ox - 0.016, oy - 0.16);
  }
  const bases = [-0.045, -0.015, 0.015, 0.045];
  const tipDx = [-1.5, -0.5, 0.5, 1.5].map((k) => k * (spread - 0.04));
  for (let f = 0; f < 4; f++) {
    const i0 = 5 + f * 4;
    const x = ox + bases[f];
    const y0 = oy - 0.17;
    if (ext[f + 1]) {
      set(i0, x, y0);
      set(i0 + 1, x + tipDx[f] * 0.3, y0 - 0.05);
      set(i0 + 2, x + tipDx[f] * 0.7, y0 - 0.09);
      set(i0 + 3, x + tipDx[f], y0 - 0.13);
    } else {
      set(i0, x, y0);
      set(i0 + 1, x, y0 - 0.04);
      set(i0 + 2, x, y0 - 0.01);
      set(i0 + 3, x, y0 + 0.02);
    }
  }
  return P;
}

function run(ext, motion, frames = 30, opts = {}) {
  const rec = new ctx.ActionRecognizer();
  let result = null;
  const seen = new Set();
  for (let i = 0; i < frames; i++) {
    const t = i / frames;
    const { dx, dy } = motion(i, t);
    const lm = makeHand(ext, 0.5 + dx, 0.6 + dy, opts.spread);
    const feats = classifier.extractFeatures(lm);
    const r = rec.addFrame(lm, feats, i * 33);
    if (r) { seen.add(r.id); result = r; }
  }
  return { result, seen };
}

const still = () => ({ dx: 0, dy: 0 });
const waveX = (i) => ({ dx: 0.08 * Math.sin(i * 0.9), dy: 0 });
const waveY = (i) => ({ dx: 0, dy: 0.08 * Math.sin(i * 0.9) });
const circle = (i) => ({ dx: 0.08 * Math.cos(i * 0.5), dy: 0.08 * Math.sin(i * 0.5) });

const OPEN = [true, true, true, true, true];
const OPEN4 = [false, true, true, true, true];
const FIST = [false, false, false, false, false];
const Y = [true, false, false, false, true];
const HORNS = [false, true, false, false, true];
const ILY = [true, true, false, false, true];
const THUMB = [true, false, false, false, false];

const cases = [
  ['DUNG_LAI  (open palm, still)', OPEN, still, 'DUNG_LAI', {}],
  ['TAM_BIET  (open, vertical wave)', OPEN4, waveY, 'TAM_BIET', {}],
  ['VANG_DA   (fist, nod)', FIST, waveY, 'VANG_DA', {}],
  ['LAM_ON    (flat hand, circle)', OPEN4, circle, 'LAM_ON', {}],
  ['GOI_DIEN  (Y shape, shake)', Y, waveX, 'GOI_DIEN', {}],
  ['TUYET_DINH(horns, still)', HORNS, still, 'TUYET_DINH', {}],
  // Không được đổi hành vi cũ
  ['XIN_CHAO  (open, horizontal wave)', OPEN4, waveX, 'XIN_CHAO', {}],
  ['XIN_LOI   (fist, circle)', FIST, circle, 'XIN_LOI', {}],
  ['TOI_YEU_BAN (ILY, still)', ILY, still, 'TOI_YEU_BAN', {}],
  ['TUYET_VOI (thumb up, still)', THUMB, still, 'TUYET_VOI', {}],
];

let fail = 0;
for (const [name, ext, motion, expected, opts] of cases) {
  const { seen } = run(ext, motion, 30, opts);
  const ok = seen.has(expected) && seen.size === 1;
  if (!ok) fail++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  → [${[...seen].join(', ') || 'none'}]`);
}

// Không nhận nhầm: tay đứng yên / chữ cái không được kích hoạt từ động
const negatives = [
  ['Fist still → không từ nào', FIST, still],
  ['Open 4 fingers still → không từ động', OPEN4, still],
  ['Y shape still → không GOI_DIEN', Y, still],
];
for (const [name, ext, motion] of negatives) {
  const { seen } = run(ext, motion);
  const bad = ['TAM_BIET', 'VANG_DA', 'LAM_ON', 'GOI_DIEN', 'XIN_CHAO', 'XIN_LOI'].some((id) => seen.has(id));
  if (bad) fail++;
  console.log(`${bad ? 'FAIL' : 'PASS'}  ${name}  → [${[...seen].join(', ') || 'none'}]`);
}

console.log(fail === 0 ? '\nTất cả test đạt ✅' : `\n${fail} test lỗi ❌`);
process.exit(fail === 0 ? 0 : 1);
