# Face Recognition with Liveness Detection

A real-time biometric security system that combines **liveness detection** and **face recognition** to prevent spoofing attacks and provide secure access control with automated attendance tracking.

## Overview

This system provides a two-layer security approach:
1. **Anti-Spoofing**: Detects whether a face is real or fake (photo/video replay attack)
2. **Face Recognition**: Identifies individuals from a registered database
3. **Attendance Logging**: Records verified entries with timestamps

## How It Works

```
Webcam → 5-sec Video Capture → Liveness Detection → Face Recognition → Grant/Deny Access
                                      ↓                      ↓
                                   [Real?]            [Known Person?]
                                      ↓                      ↓
                                  Yes/No              Yes → Log Attendance
```

### Detection Pipeline

1. **Video Capture**: Records 5 seconds of webcam footage
2. **Face Detection**: Uses OpenCV DNN and MTCNN for robust face localization
3. **Liveness Check**: Custom CNN classifies each frame as real or fake
4. **Face Recognition**: Compares detected face against known encodings
5. **Access Decision**: Grants access only if face is real AND recognized

## Features

- Real-time liveness detection (prevents photo/video spoofing)
- Multi-face detection and tracking
- Attendance logging with timestamp
- Pre-trained model included (ready to use)
- Visual feedback with bounding boxes (green=real, red=fake)
- Configurable confidence thresholds

## Dataset

The model is trained on 665 face samples:
- **244 real faces**: Live camera captures
- **421 fake faces**: Photos and video replays

Sample images from training data:

**Real Face Sample**
![Real Face](dataset/real/1.png)

**Fake Face Sample**
![Fake Face](dataset/fake/85.png)

## Technology Stack

- **Deep Learning**: TensorFlow/Keras, Custom CNN (LivenessNet)
- **Computer Vision**: OpenCV, MTCNN, face_recognition library
- **ML Tools**: scikit-learn, NumPy, matplotlib

## Project Structure

```
face_recognizer/
├── final.py                    # Main execution script
├── train.py                    # Model training script
├── gather_examples.py          # Dataset preparation
├── liveness.model              # Pre-trained liveness detection model
├── le.pickle                   # Label encoder
├── attendance.csv              # Attendance log
├── dataset/
│   ├── real/                   # Real face samples (244 images)
│   └── fake/                   # Fake face samples (421 images)
├── faces/                      # Known faces database (14 individuals)
├── face_detector/              # OpenCV DNN face detector
└── pyimagesearch/
    └── livenessnet.py          # Custom CNN architecture
```

## Installation

```bash
# Install dependencies
pip install tensorflow opencv-python face-recognition mtcnn imutils scikit-learn matplotlib numpy
```

## Usage

### Running the System

```bash
python final.py
```

The system will:
- Start webcam and record 5 seconds of video
- Perform liveness detection on each frame
- If real face detected, attempt face recognition
- Log attendance if person is recognized
- Display results with visual feedback

### Training the Model

```bash
python train.py
```

Trains the LivenessNet model on the dataset (35 epochs, ~5 minutes on CPU).

### Adding New Faces

1. Add a photo to the `faces/` directory
2. Name it with the person's name (e.g., `John_Doe.jpg`)
3. Run `final.py` - it will automatically load the new face

### Preparing Dataset

```bash
python gather_examples.py
```

Extracts face crops from videos for dataset creation.

## Model Architecture (LivenessNet)

Lightweight CNN optimized for binary classification (real/fake):

```
Input (32×32×3)
  ↓
Conv2D(16) → BatchNorm → Conv2D(16) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Dense(64) → BatchNorm → Dropout(0.5)
  ↓
Dense(2, softmax) → [Real, Fake]
```

**Training Configuration**:
- Optimizer: Adam (lr=1e-4)
- Batch Size: 8
- Epochs: 35
- Validation Split: 30%
- Data Augmentation: Rotation, zoom, shift, flip

## Configuration

### Thresholds (in `final.py`)

```python
LIVENESS_THRESHOLD = 0.5    # Confidence threshold for liveness detection
FACE_MATCH_TOLERANCE = 0.5  # Distance threshold for face recognition
VIDEO_DURATION = 5          # Seconds to record
```

## Output

- **Attendance Log**: `attendance.csv` with columns [Name, Date, Time]
- **Captured Videos**: Saved in `captured_videos/` directory
- **Visual Feedback**: Real-time display with bounding boxes and labels

## Security Features

- **Anti-Spoofing**: Prevents photo and video replay attacks
- **Multi-Layer Detection**: Combines 3 detection methods (MTCNN, OpenCV DNN, face_recognition)
- **Confidence Scoring**: Adjustable thresholds for security levels
- **Video Recording**: Logs all access attempts for audit trail

## Limitations

- Requires good lighting conditions
- Works best with frontal face views
- May struggle with glasses or face coverings
- Performance depends on webcam quality

## Performance

- **Model Size**: 1.9 MB (lightweight and fast)
- **Inference Speed**: Real-time on CPU (~10-15 FPS)
- **Accuracy**: Depends on dataset quality and lighting conditions

## Future Enhancements

- Database integration (PostgreSQL/MySQL)
- Web interface for management
- Multi-camera support
- Mobile app integration
- Enhanced spoofing detection (3D masks, deepfakes)

## License

Open source - feel free to use and modify for your projects.

## Acknowledgments

- Face detection models from OpenCV and MTCNN
- Face recognition library by Adam Geitgey
- Inspired by PyImageSearch tutorials
