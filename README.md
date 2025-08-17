# 👁️ Eye Drowsiness Detection with Alarm

This project detects **eye closure (drowsiness)** in real-time using **OpenCV** + **MediaPipe FaceMesh**.  
If eyes remain closed for a certain duration, an **alarm sound** is triggered using **Pygame**.

---

## 📌 Features
- Real-time eye monitoring using webcam  
- Eye Aspect Ratio (EAR) based drowsiness detection  
- Plays an **alert alarm sound** when eyes remain closed  
- Adjustable sensitivity (EAR threshold & frame count)  
- Works on **Windows/Linux/macOS**  

---

## 🛠️ Requirements
Install the following Python libraries:

```bash
pip install opencv-python mediapipe pygame numpy
