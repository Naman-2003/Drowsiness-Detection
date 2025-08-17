import cv2
import mediapipe as mp
import numpy as np
import platform
import threading
import time
import os

# Detect system OS
system_os = platform.system()

# Alarm flag
alarm_on = False

# Alarm function
def play_alarm():
    global alarm_on
    while alarm_on:
        if system_os == "Windows":
            import winsound
            winsound.Beep(2500, 700)  # frequency, duration(ms)
        else:  # Linux / Mac (need sox installed)
            os.system('play -nq -t alsa synth 0.3 sine 440')
        time.sleep(0.5)

# Mediapipe FaceMesh setup (modern API)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# EAR calculation (Eye Aspect Ratio)
def eye_aspect_ratio(landmarks, eye_indices):
    points = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
    A = np.linalg.norm(points[1] - points[5])
    B = np.linalg.norm(points[2] - points[4])
    C = np.linalg.norm(points[0] - points[3])
    return (A + B) / (2.0 * C)

# Eye landmark indices (from Mediapipe)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Thresholds
EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 10  # frames before alarm

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # force DirectShow on Windows
closed_count = 0

if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()

print("[INFO] Eye Monitoring System started. Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            left_ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE)
            right_ear = eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0

            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if ear < EAR_THRESHOLD:
                closed_count += 1
                if closed_count >= CLOSED_FRAMES:
                    cv2.putText(frame, "ALERT! Eyes Closed", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    if not alarm_on:
                        alarm_on = True
                        threading.Thread(target=play_alarm, daemon=True).start()
            else:
                closed_count = 0
                alarm_on = False
    else:
        cv2.putText(frame, "No face detected", (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Always show webcam feed
    cv2.imshow("Eye Alert System", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
alarm_on = False
face_mesh.close()  # Clean up MediaPipe resources