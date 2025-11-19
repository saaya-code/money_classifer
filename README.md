# 💸 Tunisian Money Detector

A computer vision application that detects and counts Tunisian banknotes using YOLO object detection and Streamlit.

## Features

- **Real-time Detection**: Detects Tunisian banknotes (5, 10, 20, 50 TND) in uploaded images
- **Automatic Counting**: Calculates the total amount of money in the image
- **Visual Annotations**: Displays detected banknotes with bounding boxes
- **Web Interface**: Easy-to-use Streamlit interface for image upload and results

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Money_Classifer
```

2. Install dependencies:
```bash
pip install streamlit ultralytics opencv-python pillow numpy
```

## Usage

### Web Application

Run the Streamlit app:
```bash
streamlit run app.py
```

Then upload an image containing Tunisian banknotes to detect and count them.

### Live Camera Detection

For real-time detection using your webcam:
```bash
python live_money_calculator.py
```

## Model

The application uses a custom-trained YOLOv8 model (`best.pt`) trained to detect Tunisian banknotes:
- 5 TND
- 10 TND
- 20 TND
- 50 TND

## Project Structure

```
Money_Classifer/
├── app.py                      # Streamlit web application
├── live_money_calculator.py    # Live webcam detection
├── main.py                     # Main script
├── best.pt                     # YOLO model weights
├── models/
│   └── best.pt                # Model backup
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## Requirements

- Python >= 3.13
- Streamlit >= 1.51.0
- Ultralytics (YOLOv8)
- OpenCV
- PIL (Pillow)
- NumPy

## License

[Add your license here]

## Author

[Add your name here]
