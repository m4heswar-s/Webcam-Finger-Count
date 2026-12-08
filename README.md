# Real-Time Finger Counter (OpenCV + MediaPipe Tasks)

A real-time webcam finger-counting application built with **OpenCV** and **MediaPipe Tasks (`HandLandmarker`)**. It tracks 21 3D hand landmarks in `VIDEO` mode, scores joint angles and scale-normalized distances with temporal hysteresis (`is_prev_open`), and renders a split UI window with an interactive toggle switch.

## How It Works

1. **Webcam Input & Mirroring:** Captures live video from camera `0` (`cv.VideoCapture(0)`), flips it horizontally for a natural mirror view (`cv.flip(frame, 1)`), and converts `BGR` to `RGB` for MediaPipe.
2. **3D Hand Landmark Detection:** Runs `mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.VIDEO` with `num_hands = 1` using `hand_landmarker.task` to extract 21 hand landmarks per frame.
3. **Hand Scale Normalization:** Every ~30 frames (`frame_count == -1` or `> 30`), `scale_calculator()` computes the 3D distance from the wrist (`landmark 0`) to the middle-finger MCP joint (`landmark 9`) so finger distances adapt to how close or far your hand is from the camera.
4. **Finger State & Hysteresis Scoring:**
   - **Thumb:** Checks joint angle (`2 -> 3 -> 4`), thumb-to-index-MCP spread (`4` to `5`), and cross-palm reach (`4` to `17`), normalized by hand scale.
   - **Index, Middle, Ring, Pinky:** Checks joint angle (`MCP -> PIP -> TIP`), radial reach delta from the wrist (`tip - base` normalized distance), and tip-to-base normalized distance (`tip` to `MCP`).
   - `isapproved()` aggregates metric scores against `FINGER_MEASUREMENTS` and falls back to `is_prev_open` on borderline values to reduce count jitter.
5. **Split Window & Toggle Controls:**
   - **Left panel:** Shows the live finger count (`Fingers:`) and a toggle button at `(50, 100)` to `(105, 130)`.
   - **Click the toggle switch:** Swaps between `offswitch.png` (live webcam view) and `onswitch.png` (blacked-out frame).
   - **Press `q` or close the window:** Stops the loop, releases the webcam, and closes OpenCV windows.

## Hand Positioning & Usage Instructions

- **Number of Hands (`1` Hand Only):** The detector is configured with `num_hands = 1` and reads `result.hand_landmarks[0]`. Hold **only one hand** in front of the webcam at a time; if more than one hand is shown, only the first detected hand is evaluated.
- **How to Face Your Hand:**
  - **Face your palm toward the camera:** Hold your hand with the **palm facing the webcam** and fingers slightly separated so landmarks and joint angles stay clearly visible.
  - **Avoid extreme side/edge angles:** Turning your hand sideways or edge-on causes fingers to overlap along the depth axis, which can distort joint angles and normalized distances.
  - **Keep the full hand framed:** Keep your entire hand (wrist through fingertips) inside the camera view at roughly `30–80 cm` (`1–2.5 ft`) with steady lighting and a clean background.

## Where to Get `hand_landmarker.task` & Required Files

`hand_landmarker.task` is **not** included in this GitHub repository. Download the official model file from Google Cloud Storage (see the [Google AI Edge Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)):

- **Model URL:** `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`

Place it in the project root alongside your script and switch images:

```text
<your-repository-name>/
├── main.py                # Application script
├── requirements.txt       # Python package dependencies
├── hand_landmarker.task   # Downloaded MediaPipe Hand Landmarker model
├── offswitch.png          # Switch OFF image (resized to 55x30)
└── onswitch.png           # Switch ON image (resized to 55x30)