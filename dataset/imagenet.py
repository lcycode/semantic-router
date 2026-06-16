import torchvision.datasets

from dataset.base import VisionData


class ImageNetDataset(torchvision.datasets.ImageNet):
    def __init__(self, path: str = "./data/ImageNet", split="val", transform=None):
        super().__init__(root=path, split=split, transform=transform)
        self.questions = ["Describe this image."]

    def __getitem__(self, idx) -> VisionData:
        image, label = super().__getitem__(idx)
        response = VisionData(
            image=image,
            label=str(label),
            question=self.questions[idx % len(self.questions)],
            answer="Unknown.",
        )
        return response
