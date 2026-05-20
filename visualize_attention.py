import torch
import timm

import cv2
import numpy as np

from PIL import Image

import matplotlib.pyplot as plt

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
# LOAD ViT MODEL
# =====================================================

model = timm.create_model(

    'vit_base_patch16_224',

    pretrained=False,

    num_classes=len(classes)
)

# Disable fused attention
# so attention maps become accessible

for block in model.blocks:

    block.attn.fused_attn = False

# Load trained weights

model.load_state_dict(

    torch.load(
        "vit_model.pth",
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()

print("ViT loaded")

# =====================================================
# STORE ATTENTION
# =====================================================

attentions = []

# =====================================================
# CUSTOM ATTENTION FORWARD
# =====================================================

def my_forward_wrapper(attn_obj):

    def forward(x, attn_mask=None, is_causal=False):

        B, N, C = x.shape

        qkv = attn_obj.qkv(x)

        qkv = qkv.reshape(

            B,
            N,
            3,
            attn_obj.num_heads,
            C // attn_obj.num_heads
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        # =============================================
        # ATTENTION COMPUTATION
        # =============================================

        attn = (q @ k.transpose(-2, -1))

        attn = attn.softmax(dim=-1)

        # Save attention map
        attentions.append(attn.detach().cpu())

        # =============================================
        # APPLY ATTENTION TO VALUES
        # =============================================

        x = (attn @ v)

        x = x.transpose(1, 2)

        x = x.reshape(B, N, C)

        x = attn_obj.proj(x)

        x = attn_obj.proj_drop(x)

        return x

    return forward

# =====================================================
# PATCH ALL TRANSFORMER BLOCKS
# =====================================================

for block in model.blocks:

    block.attn.forward = my_forward_wrapper(
        block.attn
    )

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
# LOAD IMAGE
# =====================================================

IMAGE_PATH = "test.jpg"

image = Image.open(IMAGE_PATH).convert("RGB")

input_tensor = transform(image)

input_tensor = input_tensor.unsqueeze(0)

input_tensor = input_tensor.to(DEVICE)

# =====================================================
# FORWARD PASS
# =====================================================

with torch.no_grad():

    outputs = model(input_tensor)

    prediction = torch.argmax(
        outputs,
        dim=1
    )

predicted_class = classes[
    prediction.item()
]

print("Prediction:", predicted_class)

# =====================================================
# GET LAST LAYER ATTENTION
# =====================================================

attention = attentions[-1]

# Shape:
# [batch, heads, tokens, tokens]

attention = attention[0]

# Average across heads

attention = attention.mean(dim=0)

# CLS token attends to all image patches

cls_attention = attention[0, 1:]

# Convert to numpy

cls_attention = cls_attention.numpy()

# =====================================================
# RESHAPE TO PATCH GRID
# =====================================================

grid_size = 14

attention_map = cls_attention.reshape(
    grid_size,
    grid_size
)

# Normalize

attention_map = (

    attention_map - attention_map.min()

) / (

    attention_map.max() - attention_map.min()
)

# Resize heatmap to image size

attention_map = cv2.resize(

    attention_map,

    (224, 224)
)

# =====================================================
# ORIGINAL IMAGE
# =====================================================

original = image.resize((224, 224))

original = np.array(original)

# =====================================================
# DISPLAY RESULTS
# =====================================================

plt.figure(figsize=(12, 6))

# -----------------------------------------------------
# ORIGINAL IMAGE
# -----------------------------------------------------

plt.subplot(1, 2, 1)

plt.imshow(original)

plt.title("Original Image")

plt.axis("off")

# -----------------------------------------------------
# ATTENTION HEATMAP
# -----------------------------------------------------

plt.subplot(1, 2, 2)

plt.imshow(original)

plt.imshow(

    attention_map,

    cmap='jet',

    alpha=0.5
)

plt.title(

    f"Attention Map\nPrediction: {predicted_class}"
)

plt.axis("off")

plt.tight_layout()

plt.show()