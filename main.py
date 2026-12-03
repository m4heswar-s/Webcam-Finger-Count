import cv2 as cv
import mediapipe as mp 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import time
import math

# borderline range of finger measurement

FINGER_MEASUMENTS ={
    "thumb": {
        "joint_ang": (125, 150),
        "spread_norm": (0.45, 0.70),
        "cross_palm_norm": (0.95, 1.25)
    },
    "index": {
        "joint_ang": (120, 155),
        "reach_delta_norm": (0.05, 0.25),
        "tip_base_norm": (0.55, 0.85)
    },
    "middle": {
        "joint_ang": (120, 155),
        "reach_delta_norm": (0.05, 0.30),
        "tip_base_norm": (0.55, 0.90)
    },
    "ring": {
        "joint_ang": (115, 155),
        "reach_delta_norm": (0.00, 0.25),
        "tip_base_norm": (0.50, 0.80)
    },
    "pinky": {
        "joint_ang": (110, 150),
        "reach_delta_norm": (-0.05, 0.18),
        "tip_base_norm": (0.40, 0.65)
    }
}

def joint_ang_calculate(point1, point2, vertex):
    """Return the angle formed at vertex between point1 and point2"""

    # create vector
    v1 = (point1.x - vertex.x, point1.y - vertex.y, point1.z - vertex.z)
    v2 = (point2.x - vertex.x, point2.y - vertex.y, point2.z - vertex.z)

    #  dot product
    dot_product = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

    #  magnitude
    v1_mag = math.hypot(v1[0], v1[1], v1[2])
    v2_mag = math.hypot(v2[0], v2[1], v2[2])

    if v1_mag < 1e-6 or v2_mag < 1e-6:
        return 0.0
    
    #  calculate angle and clamp cosine value to [-1.0, 1.0]
    cos_theta = max(-1.0, min(1.0, dot_product / (v1_mag * v2_mag)))
    angle_deg = math.degrees(math.acos(cos_theta))

    return angle_deg

def normalize_dist(point1, point2, scale):
    x_diff = point1.x - point2.x
    y_diff = point1.y - point2.y
    z_diff = point1.z - point2.z
    dist = math.hypot(x_diff, y_diff, z_diff)

    if scale < 1e-6:
        return 0.0
    
    return dist/scale

def scale_calculator(hand):
    x_diff = hand[0].x - hand[9].x
    y_diff = hand[0].y - hand[9].y
    z_diff = hand[0].z - hand[9].z
    scale = math.hypot(x_diff, y_diff, z_diff)

    return scale

def finger_counter(hand):
    count = 0

    # thumb






def distbetw(p,q):
    diffx = p.x - q.x
    diffy = p.y - q.y
    diffz = p.z - q.z
    return math.sqrt(diffx**2 + diffy**2 + diffz**2)


base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options = base_options,
    running_mode = vision.RunningMode.VIDEO,
    num_hands = 1
)

webcam = cv.VideoCapture(0)
start_time = time.monotonic()

with vision.HandLandmarker.create_from_options(options) as detector:
    while True:
        if not webcam.isOpened():
            break

        ret, frame = webcam.read()
        if not ret:
            print("Frame is not loaded")
            break
        frame = cv.flip(frame, 1)
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        timestamp = int((time.monotonic()-start_time) *1000)
        mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect_for_video(mpImage, timestamp)
        count = 0

        if result.hand_landmarks:
            hand1 = result.hand_landmarks[0]
            finger_count = finger_counter(hand1)
            for i in range(5):
                if i ==0 :
                    d1 = distbetw(hand1[4],hand1[2])
                    d2 = distbetw(hand1[2],hand1[0])
                    d3 = distbetw(hand1[4],hand1[0])
                    d4 = distbetw(hand1[4],hand1[3])
                    d5 = distbetw(hand1[3],hand1[0])
                    d6 = distbetw(hand1[4],hand1[0])
                    d7 = distbetw(hand1[4],hand1[3])
                    d8 = distbetw(hand1[3],hand1[2])
                    d9 = distbetw(hand1[4],hand1[2])
                    d10 = distbetw(hand1[4],hand1[1])
                    d11 = distbetw(hand1[1],hand1[0])
                    d12 = distbetw(hand1[4],hand1[0])
                    
                else:
                    d1 = distbetw(hand1[4+i*4],hand1[1+i*4])
                    d2 = distbetw(hand1[1+i*4],hand1[0])
                    d3 = distbetw(hand1[4+i*4],hand1[0])
                    d4 = distbetw(hand1[4+i*4],hand1[3+i*4])
                    d5 = distbetw(hand1[3+i*4],hand1[0])
                    d6 = distbetw(hand1[4+i*4],hand1[0])
                    d7 = distbetw(hand1[4+i*4],hand1[3+i*4])
                    d8 = distbetw(hand1[3+i*4],hand1[2+i*4])
                    d9 = distbetw(hand1[4+i*4],hand1[2+i*4])
                    d10 = distbetw(hand1[4+i*4],hand1[2+i*4])
                    d11 = distbetw(hand1[2+i*4],hand1[0])
                    d12 = distbetw(hand1[4+i*4],hand1[0])

                if d3/(d1+d2) >= 0.9 and d6/(d4+d5) >= 0.9 and d9/(d7+d8) >= 0.9 and d12/(d10+d11) >= 0.9:
                    count +=1
        cv.putText(frame,f"Fingers: {count}",(int(frame.shape[1]*0.7),int(frame.shape[0]*0.3)),cv.FONT_HERSHEY_SIMPLEX,1,(0,0,0),1)
        cv.imshow("WebCam", frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

webcam.release()
cv.destroyAllWindows()
print("Program Ended!")