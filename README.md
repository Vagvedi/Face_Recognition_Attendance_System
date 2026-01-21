#  Face Recognition Attendance System

A modern, real-time facial recognition system that automatically marks attendance using deep learning and computer vision technologies.

## ✨ Features

- **Real-time Face Detection**: Uses MediaPipe for accurate and fast face detection
- **Face Recognition**: Powered by FaceNet embeddings for robust person identification
- **Automatic Attendance Marking**: Logs attendance with timestamp automatically
- **Stability Filtering**: Requires multiple consecutive frames for stable detection (reduces false positives)
- **CSV Export**: Attendance records saved in easily accessible CSV format
- **Multi-person Support**: Can recognize and track multiple individuals simultaneously

## 🛠️ Tech Stack

- **Python 3.x**: Core programming language
- **OpenCV**: Video capture and image processing
- **MediaPipe**: Face detection and landmark recognition
- **FaceNet**: Facial embeddings for recognition
- **TensorFlow Lite**: Lightweight model inference
- **Pandas**: Data management and CSV handling
- **NumPy**: Numerical computations

## 📦 Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd Face-recognition-Attendance-System
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare your dataset**
   - Create folders for each person in the `Images_Attendance/` directory
   - Add clear facial images of each person (minimum 3-5 images recommended)
   - Supported formats: JPG, PNG
   ```
   Images_Attendance/
   ├── Person1/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── image3.jpg
   └── [other_persons]/
   ```

## 🚀 Usage

Run the main attendance system:
```bash
python main.py
```

The system will:
1. Initialize your webcam
2. Load all known faces from `Images_Attendance/` folder
3. Start real-time face detection and recognition
4. Mark attendance automatically when a person is detected
5. Log results to `Attendance.csv`

### Keyboard Controls
- **ESC** or **Q**: Exit the application

## ⚙️ Configuration

Edit `main.py` to adjust these parameters:

```python
GLOBAL_THRESHOLD = 0.75      # Confidence threshold (0-1, higher = stricter)
STABILITY_FRAMES = 7          # Frames required for stable detection
```

## 📊 Output

Attendance is recorded in `Attendance.csv` with the following format:

| Name | Time |
|------|------|
| Ron | 14:30:45 |
| John | 14:31:12 |

## 📁 Project Structure

```
Face-recognition-Attendance-System/
├── main.py                    # Main application script
├── requirements.txt           # Python dependencies
├── Attendance.csv            # Attendance records
├── README.md                 # Project documentation
├── Images_Attendance/        # Training face images
│   └── [person_name]/
└── models/                   # Pre-trained models
    ├── face_detector.tflite
    └── face_landmarker.task
```

## 🎯 How It Works

1. **Face Detection**: MediaPipe detects faces in each video frame
2. **Face Embeddings**: FaceNet converts detected faces into 128-dimensional embeddings
3. **Recognition**: Compares embeddings using cosine distance against known faces
4. **Stability Check**: Requires consistent detection across multiple frames
5. **Attendance Marking**: Records name and timestamp when confidence exceeds threshold

## ⚠️ Requirements

- Webcam/camera access
- Adequate lighting for face detection
- Clear facial images in the dataset
- Minimum Python 3.7

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest improvements
- Enhance the recognition algorithm
- Add new features

## 📝 License

This project is open source and available for educational and commercial use.



## 💡 Tips for Best Results

- Ensure good lighting conditions
- Include diverse angles and expressions in training images
- Clean camera lens for clear video feed
- Adjust `GLOBAL_THRESHOLD` if getting false positives/negatives
- Add more images per person for better accuracy
- Keep facial images recent and representative

---

**Made with ❤️ for smart attendance systems**
