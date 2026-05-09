import cv2
import mediapipe as mp
import os

# =========================================================
# SETTINGS
# =========================================================

# Name of the gesture class currently being collected
# Later we will change this to:
# peace, stop, okay, etc.
GESTURE_NAME = "thumbs_up"

# Folder where collected images will be saved
SAVE_DIR = f"dataset/collected/{GESTURE_NAME}"

# Most Vision Transformers (ViTs) expect 224x224 input images
# so we resize all cropped hand images to this size
IMG_SIZE = 224

# Creates folder automatically if it does not already exist
# exist_ok=True prevents errors if folder already exists
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# MEDIAPIPE HAND TRACKING SETUP
# =========================================================

# Loading MediaPipe's hand tracking module
mp_hands = mp.solutions.hands

# Creating the actual hand detector object
hands = mp_hands.Hands(

    # False because we are using continuous webcam video
    # instead of isolated static images
    static_image_mode=False,

    # Only track one hand for simplicity initially
    max_num_hands=1,

    # Minimum confidence required for initial hand detection
    min_detection_confidence=0.7,

    # Minimum confidence required for stable tracking
    # between frames
    min_tracking_confidence=0.7
)

# =========================================================
# CAMERA SETUP
# =========================================================

# Connects to default webcam
# 0 = primary/default webcam
cap = cv2.VideoCapture(0)

# Counts total saved images
# Counts frames processed
# Used for automatic periodic image saving
# Counts total existing images already in folder
count = len(os.listdir(SAVE_DIR))

# Counts processed frames
frame_count = 0

print("Collecting images automatically...")
print("Press CTRL+C in terminal to stop")

# =========================================================
# MAIN LOOP
# =========================================================

# Infinite loop continuously reading webcam frames
while True:

    # Reads one frame from webcam
    success, frame = cap.read()

    # If frame reading fails, exit loop
    if not success:
        break

    # Flip image horizontally so webcam behaves like mirror
    # More natural interaction
    frame = cv2.flip(frame, 1)

    # OpenCV uses BGR color format
    # MediaPipe expects RGB
    # Therefore conversion is necessary
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Running MediaPipe's internal ML model
    # Internally:
    # - hand detection CNN runs
    # - landmarks are predicted
    # - temporal tracking is applied
    results = hands.process(rgb)

    # If at least one hand is detected
    if results.multi_hand_landmarks:

        # Loop through detected hands
        # (only one in our case)
        for hand_landmarks in results.multi_hand_landmarks:

            # Get image dimensions
            h, w, _ = frame.shape

            # Lists storing x/y coordinates of landmarks
            x_coords = []
            y_coords = []

            # Each hand has 21 landmarks
            # MediaPipe gives NORMALIZED coordinates:
            # 0 → 1 instead of actual pixels
            for lm in hand_landmarks.landmark:

                # Convert normalized x coordinate into pixel coordinate
                # Example:
                # lm.x = 0.5 means center of image width
                x_coords.append(int(lm.x * w))

                # Convert normalized y coordinate into pixel coordinate
                y_coords.append(int(lm.y * h))

            # Find leftmost landmark and add padding
            # max(...,0) prevents negative coordinates
            x_min = max(min(x_coords) - 30, 0)

            # Find topmost landmark and add padding
            y_min = max(min(y_coords) - 30, 0)

            # Find rightmost landmark and add padding
            # min(...,w) prevents exceeding image width
            x_max = min(max(x_coords) + 30, w)

            # Find bottommost landmark and add padding
            y_max = min(max(y_coords) + 30, h)

            # Crop only hand region from frame
            # Removes unnecessary background clutter
            hand_crop = frame[y_min:y_max, x_min:x_max]

            # Ensure crop is valid and non-empty
            if hand_crop.size != 0:

                # Resize cropped hand image to fixed dimensions
                # Neural networks require consistent input size
                hand_crop = cv2.resize(
                    hand_crop,
                    (IMG_SIZE, IMG_SIZE)
                )

                # Draw green rectangle around detected hand
                # Purely for visualization/debugging
                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )

                # =========================================================
                # AUTOMATIC IMAGE SAVING
                # =========================================================

                # Save image every 10 frames
                # Prevents saving hundreds of nearly identical images
                if frame_count % 10 == 0:

                    # Create image save path
                    # Example:
                    # dataset/collected/thumbs_up/0.jpg
                    img_path = os.path.join(
                        SAVE_DIR,
                        f"{count}.jpg"
                    )

                    # Save cropped hand image to disk
                    cv2.imwrite(img_path, hand_crop)

                    print(f"Saved image {count}")

                    # Increase image counter
                    count += 1

                # Increase frame counter
                frame_count += 1

                # Show cropped hand image
                cv2.imshow("Hand Crop", hand_crop)

    # Show original webcam feed with bounding box
    cv2.imshow("Dataset Collection", frame)

    # Required for OpenCV window updates
    cv2.waitKey(1)

# =========================================================
# CLEANUP
# =========================================================

# Release webcam resource
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()