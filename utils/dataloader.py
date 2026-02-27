import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class SketchPhotoDataset(Dataset):
    def __init__(self, sketch_dir, photo_dir):
        self.sketch_dir = sketch_dir
        self.photo_dir = photo_dir
        self.images = os.listdir(sketch_dir)[:5000]

        self.transform_sketch = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((128,128)),
            transforms.ToTensor()
        ])

        self.transform_photo = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        sketch = Image.open(os.path.join(self.sketch_dir, img_name))
        photo = Image.open(os.path.join(self.photo_dir, img_name))

        sketch = self.transform_sketch(sketch)
        photo = self.transform_photo(photo)

        return sketch, photo