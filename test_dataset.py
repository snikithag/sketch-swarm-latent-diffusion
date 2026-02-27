from utils.dataloader import SketchPhotoDataset

dataset = SketchPhotoDataset("data/sketches", "data/photos")
print("Dataset size:", len(dataset))

sketch, photo = dataset[0]
print("Sketch shape:", sketch.shape)
print("Photo shape:", photo.shape)