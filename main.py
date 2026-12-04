import cv2 as cv
import mediapipe as mp 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import time
import math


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

    # print(
    # f"Thumb -> ang: {curr_thumb_angle:.1f}, "
    # f"spread: {curr_thumb_spread:.2f}, "
    # f"cross: {curr_thumb_cross_palm:.2f}, "
    # f"prev: {is_prev_open[0]}"
    # )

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

def main():

    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options = base_options,
        running_mode = vision.RunningMode.VIDEO,
        num_hands = 1
    )

    webcam = cv.VideoCapture(0)
    start_time = time.monotonic()

    with vision.HandLandmarker.create_from_options(options) as detector:
        is_prev_open = [False] * 5
        frame_count = 0

        while True:
            if not webcam.isOpened():
                break

            ret, frame = webcam.read()
            if not ret:
                print("Frame is not loaded")
                break

            frame_count += 1
            frame = cv.flip(frame, 1)
            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

            timestamp = int((time.monotonic()-start_time) *1000)
            mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = detector.detect_for_video(mpImage, timestamp)
            count = 0

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                scale = scale_calculator(hand)
                count, is_prev_open = finger_counter(hand, scale, is_prev_open)
            else:
                is_prev_open = [False] * 5
                
            cv.putText(frame,f"Fingers: {count}",(int(frame.shape[1]*0.7),int(frame.shape[0]*0.3)),cv.FONT_HERSHEY_SIMPLEX,1,(0,0,0),1)
            cv.imshow("WebCam", frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    webcam.release()
    cv.destroyAllWindows()
    print("Program Ended!")

if __name__ == "__main__":
    main()