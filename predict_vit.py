import cv2
import mediapipe as mp

import torch
import torch.nn as nn

import timm

from PIL import Image

from torchvision import transforms

# =====================================================
# DEVICE
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

# =====================================================
# CLASS NAMES
# =====================================================

classes = [

    "fist",
    "ok",
    "peace",
    "stop",
    "thumbs_up"
]

# =====================================================
# LOAD MODEL
# =====================================================

model = timm.create_model(

    'vit_base_patch16_224',

    pretrained=False,

    num_classes=len(classes)
)

model.load_state_dict(

    torch.load(
        "vit_model.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

print("ViT model loaded")

# =====================================================
# IMAGE TRANSFORMS
# =====================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485, 0.456, 0.406],

        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================
# MEDIAPIPE HAND DETECTION
# =====================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=1,

    min_detection_confidence=0.7,

    min_tracking_confidence=0.7
)

# =====================================================
# OPEN WEBCAM
# =====================================================

cap = cv2.VideoCapture(0)

print("Press ESC to quit")

# =====================================================
# MAIN LOOP
# =====================================================

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Hand detection
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            h, w, _ = frame.shape

            x_coords = []
            y_coords = []

            # =================================================
            # GET LANDMARK COORDINATES
            # =================================================

            for lm in hand_landmarks.landmark:

                x_coords.append(int(lm.x * w))
                y_coords.append(int(lm.y * h))

            # =================================================
            # BOUNDING BOX
            # =================================================

            x_min = max(min(x_coords) - 30, 0)
            y_min = max(min(y_coords) - 30, 0)

            x_max = min(max(x_coords) + 30, w)
            y_max = min(max(y_coords) + 30, h)

            # Crop hand
            hand_crop = frame[
                y_min:y_max,
                x_min:x_max
            ]

            if hand_crop.size != 0:

                # =============================================
                # PREPROCESS FOR ViT
                # =============================================

                pil_image = Image.fromarray(

                    cv2.cvtColor(
                        hand_crop,
                        cv2.COLOR_BGR2RGB
                    )
                )

                input_tensor = transform(
                    pil_image
                )

                # Add batch dimension
                input_tensor = input_tensor.unsqueeze(0)

                input_tensor = input_tensor.to(DEVICE)

                # =============================================
                # PREDICTION
                # =============================================

                with torch.no_grad():

                    outputs = model(input_tensor)

                    _, predicted = torch.max(
                        outputs,
                        1
                    )

                gesture = classes[
                    predicted.item()
                ]

                # =============================================
                # DRAW BOX + LABEL
                # =============================================

                cv2.rectangle(

                    frame,

                    (x_min, y_min),

                    (x_max, y_max),

                    (0, 255, 0),

                    2
                )

                cv2.putText(

                    frame,

                    gesture,

                    (x_min, y_min - 10),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    1,

                    (0, 255, 0),

                    2
                )

    # =====================================================
    # SHOW FRAME
    # =====================================================

    cv2.imshow(
        "ViT Gesture Recognition",
        frame
    )

    key = cv2.waitKey(1)

    # ESC key
    if key == 27:
        break

# =====================================================
# CLEANUP
# =====================================================

cap.release()

cv2.destroyAllWindows()