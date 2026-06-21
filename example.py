import cv2
import dlib
import pyautogui
import numpy as np
from imutils import face_utils

# initialize camera
cap = cv2.VideoCapture(0)

# dlib models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# anchor point
anchor_point = None

# scroll mode
SCROLL_MODE = False

# eye aspect ratio
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)

    direction = "NONE"

    for face in faces:

        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # landmark regions
        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]
        mouth = landmarks[48:68]

        nose = landmarks[30]

        # draw rectangles similar to pdf
        x,y = nose
        w,h = 35,35

        cv2.rectangle(frame,(x-w,y-h),(x+w,y+h),(0,255,0),2)

        # eye boxes
        lx,ly = np.mean(left_eye,axis=0).astype(int)
        rx,ry = np.mean(right_eye,axis=0).astype(int)

        cv2.rectangle(frame,(lx-25,ly-15),(lx+25,ly+15),(0,255,0),2)
        cv2.rectangle(frame,(rx-25,ry-15),(rx+25,ry+15),(0,255,0),2)

        # mouth box
        mx,my = np.mean(mouth,axis=0).astype(int)
        cv2.rectangle(frame,(mx-35,my-20),(mx+35,my+20),(0,255,0),2)

        # anchor point
        if anchor_point is None:
            anchor_point = nose

        ax,ay = anchor_point

        # direction detection
        if x > ax + 35:
            direction = "RIGHT"

        elif x < ax - 35:
            direction = "LEFT"

        elif y < ay - 35:
            direction = "UP"

        elif y > ay + 35:
            direction = "DOWN"

        else:
            direction = "NONE"

        # eye aspect ratio
        leftEAR = eye_aspect_ratio(left_eye)
        rightEAR = eye_aspect_ratio(right_eye)

        # toggle scroll mode
        if leftEAR < 0.18 and rightEAR < 0.18:
            SCROLL_MODE = not SCROLL_MODE

        # scroll actions
        if SCROLL_MODE:

            if direction == "UP":
                pyautogui.scroll(40)

            elif direction == "DOWN":
                pyautogui.scroll(-40)

    # display texts exactly like screenshots
    cv2.putText(frame,"READING INPUT!",
                (30,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,0,255),
                2)

    if SCROLL_MODE:
        cv2.putText(frame,"SCROLL MODE IS ON",
                    (30,70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,0,255),
                    2)

    cv2.putText(frame,direction,
                (30,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,0,255),
                2)

    cv2.imshow("Frame",frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
