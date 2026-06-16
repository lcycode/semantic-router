import torch
from torchvision import transforms

from dataset.base import AttackDataset
from dataset.imagenet import ImageNetDataset


def load_dataset(name, *, transform=None, path=None, split="val", image_size=(448, 448)):
    if path is None:
        path = f"./data/{name}"
    _transform = transforms.Compose([transforms.Resize(image_size), transforms.ToTensor()])
    transform = _transform if transform is None else transforms.Compose([_transform, transform])
    if name.lower() == "imagenet":
        dataset = ImageNetDataset(path=path, split=split, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return dataset


def collate_fn(batch):
    label_ids = torch.cat([item["label_ids"] for item in batch])
    inputs_list = [item["inputs"] for item in batch]
    inputs = {}
    for k in inputs_list[0].keys():
        inputs[k] = torch.cat([item[k] for item in inputs_list])

    targets = torch.tensor([item["target"] for item in batch])
    images = torch.stack([item["image"] for item in batch])
    labels = [item["label"] for item in batch]
    questions = [item["question"] for item in batch]

    return {
        "inputs": inputs,
        "labels": labels,
        "label_ids": label_ids,
        "targets": targets,
        "images": images,
        "questions": questions,
    }
