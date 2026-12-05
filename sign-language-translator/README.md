# 🤟 Sign Language Translator

Real-time **ASL (American Sign Language)** alphabet translator using AI, running entirely in your web browser.

![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat&logo=html5&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat&logo=javascript&logoColor=black)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat&logo=google&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 💬 **Action & Word-Level Recognition** | Recognizes real sign actions: *Xin chào* (Hello 👋), *Xin lỗi* (Sorry 🙏), *Cảm ơn* (Thank you 💖), *Tôi yêu bạn* (ILY 🤟), *Đồng ý* (Yes ✊), *Không* (No ☝️), *Tuyệt vời* (Thumbs up 👍), *Dừng lại* (Stop ✋), *Tạm biệt* (Goodbye 🫡), *Vâng* (Yes ✊), *Làm ơn* (Please 🥺), *Gọi điện cho tôi* (Call me 🤙), *Tuyệt đỉnh* (Awesome 🤘), *Chúc mừng* (✌️) |
| 🔤 **Fingerspelling (A–Z)** | Standard alphabet recognition for spelling names, places, and technical words |
| ⚡ **Smart Mode Switching** | Seamlessly toggle between Auto/Hybrid, Action Words, and Alphabet modes |
| 📷 **Real-time Webcam Tracking** | MediaPipe Hands detects 21 3D landmarks at 30–60 FPS |
| 🔊 **Bilingual Text-to-Speech** | Auto-speaks recognized actions in **Vietnamese (`vi-VN`)** or English (`en-US`) |
| 📝 **Auto Sentence Building** | Automatically composes full conversational sentences with visual feedback |
| 📜 **Lịch sử bền vững** | Lịch sử câu đã phát âm được lưu trong trình duyệt (localStorage), có thể tải về `.txt` hoặc xóa |
| ⚡ **100% Client-Side Edge AI** | Runs locally on the browser with zero server setup needed |

---

## 🚀 Quick Start

### Option 1: Simple (Rule-based classifier)

The app works out of the box with a built-in rule-based classifier. No training required!

1. **Start a local web server** (pick any method):

   ```bash
   # Using Python
   cd sign-language-translator
   python -m http.server 8000

   # Using Node.js
   npx serve .

   # Using VS Code
   # Install "Live Server" extension → right-click index.html → "Open with Live Server"
   ```

2. **Open** [http://localhost:8000](http://localhost:8000) in your browser (Chrome / Edge recommended).

3. **Click "Start"** and show ASL hand signs to the camera!

### Option 2: Enhanced (Trained ML model)

Train a neural network for significantly improved accuracy.

1. **Install Python dependencies:**
   ```bash
   cd training
   pip install -r requirements.txt
   ```

2. **Collect training data:**
   ```bash
   python collect_data.py
   ```
   - Press **A–Z** to select a letter label
   - Show the ASL sign and press **SPACE** to record
   - Collect ~50+ samples per letter for best results
   - Press **S** to save, **Q** to quit

3. **Train the model:**
   ```bash
   python train_model.py --data dataset.csv --epochs 100
   ```

4. **Convert to TensorFlow.js:**
   ```bash
   python convert_to_tfjs.py --model-path saved_model --output-dir ../model
   ```

5. **Start the web server** and enjoy improved accuracy!

---

## 🏗️ Architecture

```
┌──────────┐     ┌──────────────┐     ┌───────────────────┐     ┌─────────────────┐
│  Webcam  │────▶│  MediaPipe   │────▶│ Feature Extraction│────▶│    Gesture       │
│  Camera  │     │  Hands (21   │     │  (63 landmark     │     │    Classifier    │
│          │     │  landmarks)  │     │   coordinates)    │     │  (Rule / ML)     │
└──────────┘     └──────────────┘     └───────────────────┘     └────────┬────────┘
                                                                         │
                                                                         ▼
                 ┌──────────────┐     ┌───────────────────┐     ┌─────────────────┐
                 │  Text-to-    │◀────│   Text Builder     │◀────│   Predicted     │
                 │  Speech      │     │  (hold-to-confirm) │     │   Letter + conf │
                 └──────────────┘     └───────────────────┘     └─────────────────┘
```

**How it works:**

1. **Camera** captures live video frames via `getUserMedia`.
2. **MediaPipe Hands** detects the hand and extracts 21 3-D landmarks per frame.
3. **Feature Extraction** flattens the landmarks into a 63-element vector (x, y, z for each landmark).
4. **Gesture Classifier** maps the feature vector to a letter:
   - *Rule-based*: geometric heuristics (finger extension, angles, distances).
   - *ML model*: a trained neural network loaded via TensorFlow.js.
5. **Text Builder** uses a hold-to-confirm strategy — hold the same gesture for a threshold duration to append the letter.
6. **TTS** speaks the composed sentence on demand using the Web Speech API.

---

## 📁 Project Structure

```
sign-language-translator/
├── index.html                     # Giao diện web chính
├── README.md                      # Tài liệu dự án
├── css/
│   └── style.css                  # Giao diện Dark/Light mode, animations & responsive
├── js/
│   ├── app.js                     # Bộ điều khiển trung tâm & State Machine nhận diện
│   ├── camera.js                  # Quản lý webcam getUserMedia
│   ├── handDetector.js            # Wrapper MediaPipe Hands (21 3D landmarks)
│   ├── gestureClassifier.js       # Phân loại ký hiệu hình học A-Z
│   ├── actionRecognizer.js        # Nhận diện hành động cử chỉ (Xin chào, Xin lỗi...)
│   ├── textBuilder.js             # Quản lý ghép chữ, từ và câu văn
│   ├── historyStore.js            # Lưu/xuất/xóa lịch sử phát âm (localStorage)
│   └── speechSynthesis.js         # Phát âm Text-to-Speech đa ngôn ngữ (vi-VN, en-US)
├── model/
│   └── README.md                  # Thư mục lưu mô hình TensorFlow.js
└── training/                      # Pipeline huấn luyện mô hình (Python)
    ├── requirements.txt           # Thư viện Python
    ├── collect_data.py            # Thu thập landmarks từ webcam
    ├── train_model.py             # Huấn luyện mạng nơ-ron sâu
    └── convert_to_tfjs.py         # Chuyển đổi sang TensorFlow.js
```

---

## 🔄 Chu Trình Nhận Diện: Rút Tay Ra Để Tiếp Tục (Hand Reset Workflow)

Để giải quyết vấn đề nhận diện quá nhanh hoặc nhảy ký tự liên tục khi giữ nguyên tay:

1. **Đưa tay vào khung hình (`HAND_SETTLING`)**:
   - Hệ thống dành khoảng 450ms để bàn tay ổn định vị trí, không kích hoạt ký hiệu trong lúc tay đang di chuyển vào camera.
2. **Thực hiện ký hiệu (`ACTIVE_TRACKING`)**:
   - **Ký hiệu tĩnh (A–Z, ILY, Thumbs up...)**: Người dùng giữ nguyên tư thế. Thanh tiến trình **Hold Timer** sẽ tăng dần từ 0% lên 100%.
   - **Hành động động (Vẫy tay chào, Xoa ngực xin lỗi...)**: Phải thực hiện trọn vẹn chu kỳ cử chỉ (đủ số lần đảo chiều hoặc góc quay).
3. **Chốt kết quả & Phát âm**:
   - Phát âm thanh chuông báo (Web Audio API), chốt từ/ký tự vào văn bản và tự động đọc to bằng giọng tiếng Việt.
4. **Khóa nhận diện (`WAITING_FOR_HAND_EXIT`)**:
   - Hệ thống lập tức khóa nhận diện và hiện thông báo: **`👋➡️ ĐÃ GHI NHẬN! Hãy rút tay ra khỏi khung hình để tiếp tục`**.
   - Trong lúc tay còn ở trước camera, hệ thống sẽ **không nhận diện tiếp** để tránh lặp từ.
5. **Rút tay ra ngoài & Đưa vào lại**:
   - Khi rút tay ra khỏi camera, hệ thống sẽ mở khóa và chuyển về trạng thái sẵn sàng (`🟢 Sẵn sàng`).
   - Đưa tay vào lại để bắt đầu ký hiệu tiếp theo!

---

## 💬 Supported Conversational Sign Actions

In natural sign language (ASL & Vietnamese Sign Language - VSL), full conversational concepts are expressed as word-level actions rather than letter-by-letter spelling:

| Action | Meaning (Tiếng Việt) | Visual Description | Detection Method |
|:---:|:---|:---|:---|
| 👋 | **Xin chào!** (Hello) | Open palm waving horizontally side-to-side | Dynamic horizontal oscillation on X axis |
| 🙏 | **Xin lỗi!** (Sorry) | Closed fist rubbing in a circular motion over the chest | Dynamic 2D circular trajectory analysis |
| 💖 | **Cảm ơn!** (Thank you) | Flat hand moving from chin forward and downward | Trajectory from chin outward + scale expansion |
| 🤟 | **Tôi yêu bạn!** (I love you) | Thumb, index, and pinky extended (universal ILY sign) | Static landmark geometric feature extraction |
| ✊ | **Đồng ý!** (Yes) | Closed fist nodding vertically up and down | Dynamic vertical oscillation on Y axis |
| ☝️ | **Không!** (No) | Index finger extended pointing up, shaking side-to-side | Dynamic index tip horizontal oscillation |
| 👍 | **Tuyệt vời!** (Good/Like) | Fist with thumb pointing straight up | Thumbs-up posture detection |
| ✋ | **Dừng lại!** (Stop) | Flat open palm facing camera steadily | Static palm check with low velocity |

---

## 🤲 Supported Fingerspelling Signs (A–Z)

The table below describes the hand shape for each letter of the ASL alphabet:

| Letter | Hand Shape Description |
|:------:|------------------------|
| **A** | Closed fist, thumb resting against the side of the index finger |
| **B** | Flat hand, four fingers together pointing up, thumb tucked across the palm |
| **C** | Hand curved into a "C" shape, like holding a cup |
| **D** | Index finger pointing up, other fingers curled into the palm touching the thumb |
| **E** | All fingers curled down, thumb tucked under the fingertips |
| **F** | Thumb and index finger touching to form a circle, other three fingers extended |
| **G** | Thumb and index finger extended pointing sideways, other fingers curled |
| **H** | Index and middle fingers extended together pointing sideways, other fingers curled |
| **I** | Pinky finger extended upward, all other fingers curled into a fist |
| **J** | Pinky extended, trace a "J" shape in the air (dynamic gesture) |
| **K** | Index and middle fingers extended and spread, thumb between them |
| **L** | Index finger and thumb extended to form an "L" shape, other fingers curled |
| **M** | Three fingers (index, middle, ring) folded over the thumb, making a fist |
| **N** | Two fingers (index, middle) folded over the thumb, making a fist |
| **O** | All fingers curved inward to touch the thumb, forming an "O" |
| **P** | Like "K" but tilted downward (wrist bent, fingers pointing down) |
| **Q** | Like "G" but tilted downward (thumb and index pointing down) |
| **R** | Index and middle fingers extended and crossed |
| **S** | Closed fist, thumb wrapped over the front of the fingers |
| **T** | Thumb tucked between the index and middle fingers in a fist |
| **U** | Index and middle fingers extended together pointing up, other fingers curled |
| **V** | Index and middle fingers extended and spread apart (peace/victory sign) |
| **W** | Index, middle, and ring fingers extended and spread apart, pinky and thumb curled |
| **X** | Index finger bent into a hook shape, other fingers curled |
| **Y** | Thumb and pinky extended outward, other fingers curled (hang-loose) |
| **Z** | Index finger extended, trace a "Z" shape in the air (dynamic gesture) |

> **Note:** Letters **J** and **Z** involve motion and are best suited for rule-based detection or sequence models.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) | Real-time hand landmark detection (21 key-points) |
| [TensorFlow.js](https://www.tensorflow.org/js) | In-browser ML inference for the trained classifier |
| [TensorFlow / Keras](https://www.tensorflow.org/) | Model training (Python) |
| [Web Speech API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API) | Text-to-Speech output |
| HTML / CSS / JavaScript | Front-end user interface |
| OpenCV + MediaPipe (Python) | Training data collection |
| scikit-learn | Feature scaling, train/test splitting, evaluation metrics |

---

## 📊 Model Training

### Pipeline Overview

```
collect_data.py          train_model.py              convert_to_tfjs.py
┌─────────────┐     ┌────────────────────┐     ┌──────────────────────┐
│ Webcam       │     │ Load CSV           │     │ Load SavedModel      │
│ ↓            │     │ ↓                  │     │ ↓                    │
│ MediaPipe    │────▶│ StandardScaler     │────▶│ tfjs.converters      │
│ ↓            │     │ ↓                  │     │ ↓                    │
│ Record to    │     │ Train/Val/Test     │     │ model.json + weights │
│ CSV          │     │ Split (70/15/15)   │     │ + label_mapping.json │
└─────────────┘     │ ↓                  │     │ + scaler_params.json │
                     │ Neural Network     │     └──────────────────────┘
                     │ ↓                  │
                     │ Evaluate & Save    │
                     └────────────────────┘
```

### Model Architecture

```
Input (63 features: 21 landmarks × 3 coordinates)
  │
  ├─▶ Dense(256, ReLU) → BatchNorm → Dropout(0.3)
  ├─▶ Dense(128, ReLU) → BatchNorm → Dropout(0.3)
  ├─▶ Dense(64,  ReLU) → Dropout(0.2)
  └─▶ Dense(26, Softmax)  →  Predicted letter (A–Z)
```

### Data Augmentation

Each recorded sample is augmented **5×** with:
- **Gaussian noise** (σ = 0.005) on landmark coordinates
- **Random scaling** (90%–110%)
- **Random 2-D rotation** (±15°)

This helps the model generalise across different hand sizes, positions, and orientations.

### Training Tips

- Collect at least **50 samples per letter** (300 effective samples with augmentation).
- Use consistent lighting and a clean background.
- Vary hand distance and slight rotations while recording.
- Training for **100 epochs** with early stopping is typically sufficient.
- Expected accuracy: **90–98%** depending on dataset quality.

---

## 🖥️ Browser Compatibility

| Browser | Status |
|---------|--------|
| Chrome 90+ | ✅ Fully supported |
| Edge 90+ | ✅ Fully supported |
| Firefox 90+ | ⚠️ WebGL support varies |
| Safari 15+ | ⚠️ Limited MediaPipe support |

> A modern browser with **WebGL** and **getUserMedia** support is required.

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. Fork this repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 👥 Team

<!-- Add your team members here -->

| Name | Role | Contact |
|------|------|---------|
| *Your Name* | Developer | [GitHub](https://github.com/) |
| *Team Member* | Developer | [GitHub](https://github.com/) |

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


---

## 📚 Từ vựng hiện có (15 từ)

| Từ | Loại | Cách thực hiện |
|----|------|----------------|
| Xin chào! 👋 | Động | Xòe tay vẫy **ngang** |
| Tạm biệt! 🫡 | Động | Xòe tay vẫy **dọc** (lên xuống) |
| Xin lỗi! 🙏 | Động | Nắm tay xoa vòng tròn |
| Cảm ơn! 💖 | Động | Tay mở từ cằm đưa ra trước |
| Không! ☝️ | Động | Lắc ngón trỏ |
| Vâng / Đồng ý ✊ | Động | Nắm tay gật lên xuống |
| Làm ơn 🥺 | Động | Bàn tay mở xoa vòng tròn |
| Gọi điện cho tôi 🤙 | Động | Cái + út duỗi, lắc nhẹ |
| Tôi tên là 🪪 | Tĩnh | Cái + trỏ + giữa duỗi |
| Tôi yêu bạn! 🤟 | Tĩnh | Cái + trỏ + út duỗi (ILY) |
| Tuyệt vời! 👍 | Tĩnh | Giơ ngón cái |
| Chúc mừng / Vui vẻ! ✌️ | Tĩnh | Chữ V (trỏ + giữa) |
| Dừng lại! ✋ | Tĩnh | Xòe 5 ngón, giữ yên |
| Tuyệt đỉnh! 🤘 | Tĩnh | Trỏ + út duỗi, cái gập |

> Các từ **động** phải có chuyển động rõ ràng nên không lấn át chữ cái A–Z; các từ **tĩnh** mới
> (Dừng lại, Tuyệt đỉnh) bị tắt khi mô hình đã train nhận ra bàn tay đang đánh vần chữ cái.

### 🧪 Kiểm thử

```bash
cd sign-language-translator
node tests/actionRecognizer.test.js
```
Test dùng bàn tay giả lập (21 landmark) để kiểm tra từng từ và đảm bảo các từ cũ không bị ảnh hưởng.
