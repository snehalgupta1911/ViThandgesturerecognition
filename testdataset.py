from utils.dataset import HandGestureDataset

dataset = HandGestureDataset(
    "dataset/train"
)

print("Number of samples:", len(dataset))

print("Classes:", dataset.classes)

image, label = dataset[0]

print("Image shape:", image.shape)

print("Label:", label)