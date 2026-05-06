# 🚗Car-Number-Plate-Detection-Using-Yolo-V8
A Digital Signal Processing and Computer Vision project developed using the YOLOv8 model in Visual Studio, trained on a dataset of approximately 24,000 license plate images. The system successfully detects and performs OCR on license plates from high-speed vehicle footage (up to 120 km/h), generating accurate annotated output.
Nice — this screenshot actually helps a lot. Your repo already looks solid; we just need to reflect the *real structure* so it looks professional to recruiters.


## 📌 Overview

This project implements a complete pipeline for **vehicle detection, license plate recognition, and tracking** from video streams using deep learning and computer vision techniques.

It uses **YOLOv8** for detection, **SORT** for tracking, and **EasyOCR** for extracting license plate text.

---

## 🎯 Features

* Vehicle & license plate detection
* Multi-object tracking using SORT
* OCR-based number plate recognition
* Frame interpolation for missing detections
* Annotated video output generation

---

## 🛠️ Tech Stack

* Python
* YOLOv8 (Ultralytics)
* OpenCV
* NumPy
* EasyOCR
* SORT Tracking Algorithm

---

## 📂 Project Structure

```bash
├── models/                         # Trained models (if any custom)
├── sort/                           # SORT tracking implementation
├── yolov8n.pt                      # YOLOv8 pretrained model

├── main.py                         # Main pipeline (detection + tracking + OCR)
├── utils.py                        # Helper functions (OCR validation etc.)
├── interpolate_data.py             # Bounding box interpolation
├── visualize_data.py               # Visualization of processed data
├── 2ND_TEST.py                     # Additional testing script

├── number_plate_detector-fine-tune.ipynb   # Model training notebook

├── sample.mp4                      # Input test video
├── video2.mp4                      # Additional input video
├── out.mp4                         # Output video
├── out1.mp4                        # Output video

├── test.csv                        # Detection data
├── test_interpolated.csv           # Interpolated results

├── README.md                       # Project documentation
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/plate-detection-yolov8.git
cd plate-detection-yolov8

pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
python main.py
```

📥 Input: Video file (e.g., `sample.mp4`)
📤 Output: Annotated video (`out.mp4`)

---

## 🧠 Workflow

### 1. Detection

* YOLOv8 detects vehicles and license plates

### 2. Tracking

* SORT assigns unique IDs to vehicles across frames

### 3. Plate Mapping

* License plates mapped to vehicles using bounding boxes

### 4. OCR

* EasyOCR extracts plate numbers
* Validation applied via `utils.py`

### 5. Interpolation

* Missing detections handled using `interpolate_data.py`

### 6. Output Generation

* Final annotated video with:

  * Bounding boxes
  * Plate numbers
  * Confidence scores

---

## 📊 Results

* Accurate detection and tracking
* Smooth video output with interpolation
* Functional OCR extraction for number plates

---

## ⚠️ Challenges

* High-speed vehicle detection (target: 120 km/h)
* Limited dataset for fast-moving vehicles
* Lighting and occlusion issues

---

## 🚀 Future Improvements

* Improve high-speed detection accuracy
* Train custom OCR model
* Real-time deployment (edge devices / CCTV systems)
* Integration with surveillance systems

---

## 👨‍💻 Contributors

* **Syed Adil Shah**
* Sudais Khan
* Noor Ud Din Zangi
* Hasnain Yousaf



