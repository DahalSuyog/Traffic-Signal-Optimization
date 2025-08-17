# dataset.py
import os
import torch
import xml.etree.ElementTree as ET
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# Map class names to indices
CLASS_NAME_TO_ID = {
    'car': 1,
    'motorbike': 2,
    'bike': 2,  # add lowercase version
    'Bike': 2   # or add exact name from XML
}


class CustomDataset(Dataset):
    def __init__(self, root, transforms=None):
        """
        root: path to 'dataset/' folder containing 'images/' & 'annotations/' subfolders
        transforms: torchvision transforms to apply to images
        """
        self.root = root
        self.img_dir = os.path.join(root, 'images')
        self.ann_dir = os.path.join(root, 'annotations')
        self.transforms = transforms

        # List all image files
        self.img_files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        max_retries = 10  # avoid infinite loop

        for attempt in range(max_retries):
            # Load image
            img_name = self.img_files[idx]
            img_path = os.path.join(self.img_dir, img_name)
            img = Image.open(img_path).convert("RGB")

            # Load and parse annotation
            xml_path = os.path.join(self.ann_dir, img_name.replace('.jpg', '.xml')
                                                    .replace('.jpeg', '.xml')
                                                    .replace('.png', '.xml'))

            # Make sure the file exists
            if not os.path.exists(xml_path):
                print(f"[Warning] Annotation not found for: {img_name}")
                idx = (idx + 1) % len(self.img_files)
                continue

            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except Exception as e:
                print(f"[Warning] Failed to parse XML: {xml_path} ({e})")
                idx = (idx + 1) % len(self.img_files)
                continue

            boxes = []
            labels = []
            for obj in root.findall('object'):
                name = obj.find('name').text.strip().lower()
                if name not in CLASS_NAME_TO_ID:
                    continue

                bndbox = obj.find('bndbox')
                try:
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    # Check for invalid box
                    if xmax <= xmin or ymax <= ymin:
                        continue
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(CLASS_NAME_TO_ID[name])
                except:
                    continue  # skip if any bbox value is missing

            if len(boxes) == 0:
                print(f"[Warning] Skipping image {img_name} due to no valid boxes")
                idx = (idx + 1) % len(self.img_files)
                continue

            # Valid data
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

            target = {
                'boxes': boxes,
                'labels': labels,
                'image_id': torch.tensor([idx])
            }

            if self.transforms:
                img = self.transforms(img)

            return img, target

        raise ValueError("Too many invalid samples in dataset. Please check annotations.")


def get_transform(train):
    transforms = []
    transforms.append(T.ToTensor())
    # You could add data augmentation here if train=True
    return T.Compose(transforms)
