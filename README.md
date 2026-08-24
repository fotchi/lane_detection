# 🛣️ CNN Lane Detection for Autonomous Driving

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A Deep Learning computer vision pipeline using a **Convolutional Neural Network (CNN)** to perform real-time lane line detection and pixel-level segmentation on video feeds for autonomous vehicle navigation.

---

## 🌟 Key Features

* **Deep Learning Lane Segmentation:** Predicts road lane boundaries directly from camera frames using a trained CNN architecture.
* **End-to-End Pipeline:** Processes raw road footage (`.mp4`) and outputs annotated video with highlighted lane areas.
* **Model Analytics:** Includes visualization scripts for model accuracy/loss history (`training_history.png`) and sample predictions (`predictions_samples.png`).

---

## 📁 Repository Structure

```text
CNN-Lane-Detection/
 ├── detection.py              # Main inference script for lane line prediction
 ├── detection_model.h5        # Pretrained CNN model weights
 ├── Lane detect test data.mp4 # Sample input video feed
 ├── output_video_lanes1.mp4   # Output processed video with detected lanes
 ├── predictions_samples.png   # Sample visualization results
 ├── training_history.png      # Training/Validation accuracy and loss curves
 ├── requirements.txt          # Python dependencies
 └── README.md                 # Project documentation
