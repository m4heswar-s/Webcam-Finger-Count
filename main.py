import cv2 as cv
import mediapipe as mp
import numpy as np 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import time
import math

SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 500

# borderline range of finger measurement
FINGER_MEASUREMENTS ={
    "thumb": {
        "joint_ang": (135.0, 160.0),
        "spread_norm": (0.42, 0.52),
        "cross_palm_norm": (0.82, 0.96),
    },
    "index": {
        "joint_ang": (120.0, 155.0),
        "reach_delta_norm": (0.05, 0.25),
        "tip_base_norm": (0.55, 0.85)
    },
    "middle": {
        "joint_ang": (120.0, 155.0),
        "reach_delta_norm": (0.05, 0.30),
        "tip_base_norm": (0.55, 0.90)
    },
    "ring": {
        "joint_ang": (115.0, 155.0),
        "reach_delta_norm": (0.00, 0.25),
        "tip_base_norm": (0.50, 0.80)
    },
    "pinky": {
        "joint_ang": (110.0, 150.0),
        "reach_delta_norm": (-0.05, 0.18),
        "tip_base_norm": (0.40, 0.65)
    }
}

HAND_CONNECTIONS = [
    # Wrist base
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
]


def draw_landmark(hand, frame):
    #Draw line
    for connections in HAND_CONNECTIONS:
        pt1 = (int(hand[connections[0]].x*frame.shape[1]), int(hand[connections[0]].y*frame.shape[0]))
        pt2 = (int(hand[connections[1]].x*frame.shape[1]), int(hand[connections[1]].y*frame.shape[0]))
        cv.line(
            frame, 
            pt1,
            pt2, 
            color=(57, 255, 20),
            thickness=2,
            lineType=cv.LINE_AA
        )
    #Draw dot
    for i in range(21):
        cv.circle(
            frame,
            (int(hand[i].x*frame.shape[1]), int(hand[i].y*frame.shape[0])),
            radius=2,
            color=(0, 0, 255),
            thickness=-1,
            lineType=cv.LINE_AA
        )


def joint_ang_calculate(point1, vertex, point2):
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


def isapproved(finger, vals_to_check, is_prev_open):
    finger_values = FINGER_MEASUREMENTS[finger]
    score = 0
    for val, key in zip(vals_to_check, finger_values.keys()):
        if val >= finger_values[key][1]:
            score += 1
        elif val < finger_values[key][0]:
            score -= 1
        else:
            score += 1 if is_prev_open else -1 

    if score > 0 :
        return True
    elif score < 0:
        return False
    else:
        return is_prev_open
    

def finger_counter(hand, scale, is_prev_open):
    count = 0
    # thumb
    curr_thumb_angle = joint_ang_calculate(hand[2],hand[3],hand[4])
    curr_thumb_spread = normalize_dist(hand[4], hand[5], scale)
    curr_thumb_cross_palm = normalize_dist(hand[4], hand[17], scale)

    if isapproved("thumb", [curr_thumb_angle, curr_thumb_spread, curr_thumb_cross_palm], is_prev_open[0]):
        count += 1
        is_prev_open[0] = True
    else: 
        is_prev_open[0] = False

    # remaining fingers
    remain_finger = ["index", "middle", "ring", "pinky"]
    for i, k in zip(range(0, 16, 4), range(4)):
        curr_angle = joint_ang_calculate(hand[5+i],hand[6+i],hand[8+i])
        curr_tip_wrist_norm = normalize_dist(hand[8+i], hand[0], scale)
        curr_base_wrist_norm = normalize_dist(hand[5+i], hand[0], scale)
        curr_tip_base_norm = normalize_dist(hand[8+i], hand[5+i], scale)
        if isapproved(remain_finger[k], [curr_angle, (curr_tip_wrist_norm - curr_base_wrist_norm), curr_tip_base_norm], is_prev_open[k+1]):
            count += 1
            is_prev_open[k+1] = True
        else: 
            is_prev_open[k+1] = False

    return count, is_prev_open


def changeWindow(event, x, y, flags, state):
    if event == cv.EVENT_LBUTTONDOWN and 50 < x < 105 and 100 < y < 130:
        if state["is_toggled"]:
            state["window_frame"][100:130, 50:105] = state["switch"][0]
            state["is_toggled"] = False
        else:
            state["window_frame"][100:130, 50:105] = state["switch"][1]
            state["is_toggled"] = True


def main():

    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options = base_options,
        running_mode = vision.RunningMode.VIDEO,
        num_hands = 1
    )

    border_colour = (255, 255, 255)
    box_colour = (26, 26, 24)
    offswitch = cv.imread("offswitch.png")
    offswitch = cv.resize(offswitch, (55, 30))
    onswitch = cv.imread("onswitch.png")
    onswitch = cv.resize(onswitch, (55, 30))

    window_frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), border_colour, dtype=np.uint8)
    window_frame[5 : -5, 5 : -5] = box_colour
    window_frame[ : , SCREEN_WIDTH//2-3: SCREEN_WIDTH//2+3] = border_colour
    window_frame[100:130, 50:105] = offswitch
    black_box = np.zeros((SCREEN_HEIGHT-10, SCREEN_WIDTH//2 -8, 3), dtype=np.uint8)
    cv.putText(window_frame, f"Fingers:",(40, 50), cv.FONT_HERSHEY_DUPLEX, 1.5, (62, 185, 68), 1)

    webcam = cv.VideoCapture(0)
    start_time = time.monotonic()
    is_prev_open = [False] * 5 
    frame_count = -2
    scale = None


    cv.namedWindow("FINGER COUNTER")
    has_to_draw = True
    state = {
        "switch": [offswitch, onswitch],
        "window_frame": window_frame,
        "is_toggled": False
    }
    cv.setMouseCallback("FINGER COUNTER", changeWindow, state)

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

            if state["is_toggled"]:
                frame = black_box.copy()

            timestamp = int((time.monotonic()-start_time) *1000)
            mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = detector.detect_for_video(mpImage, timestamp)
            count = 0
            if result.hand_landmarks:
                frame_count += 1
                hand = result.hand_landmarks[0]
                if has_to_draw:
                    draw_landmark(hand, frame)
                if(frame_count == -1 or frame_count > 30):
                    scale = scale_calculator(hand)
                    frame_count = 0    
                count, is_prev_open = finger_counter(hand, scale, is_prev_open)
            else:
                is_prev_open = [False] * 5
                
            resized_web_frame = cv.resize(frame, (SCREEN_WIDTH//2 -8, SCREEN_HEIGHT-10))
            window_frame_copy = window_frame.copy()
            window_frame_copy[5 : -5, SCREEN_WIDTH//2 + 3 : -5] = resized_web_frame
            cv.putText(window_frame_copy, f"{count}",(230, 50), cv.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 1)
            cv.imshow("FINGER COUNTER", window_frame_copy)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break
            if cv.getWindowProperty("FINGER COUNTER", cv.WND_PROP_VISIBLE) < 1:
                 break

    webcam.release()
    cv.destroyAllWindows()
    print("Program Ended!")

if __name__ == "__main__":
    main()