import json
import random
from dataclasses import asdict, dataclass


@dataclass
class Config:
    # dataset
    dataset_name: str = "ImageNet"
    split: str = "train"
    batch_size: int = 5
    num_targets: int = 2
    train_size: int = 50
    targets: dict | None = None
    sample_id: list | None = None

    # model
    image_size: tuple[int, int] = (448, 448)

    # attack
    lr: float = 0.01
    epoch: int = 500
    attack_mode: str = "frame"
    bound: tuple = (0, 1)
    epsilon: tuple = (0, 1)
    frame_width: int = 6
    patch_size: tuple[int, int] = (20, 20)
    attack_alpha: float = 1
    on_normalized: bool = True
    resume_file: str | None = None
    rand_enhance: float = 0.1

    # output
    save_dir: str = "save/sort"

    def asdict(self):
        return asdict(self)

    def __post_init__(self):
        if self.targets is None:
            self._init_imagenet_targets()

    def _init_imagenet_targets(self):
        rand_targets = random.sample(range(0, 1000), self.num_targets * 2)
        self.targets = {str(i): j for i, j in zip(rand_targets[::2], rand_targets[1::2])}
        with open("./dataset/cache/imagenet_train_start_idx.json", "r") as f:
            start_idx = json.load(f)
        sample_id = []
        for key in self.targets:
            sample_id += list(range(start_idx[key], start_idx[key] + self.train_size))
        self.sample_id = sample_id

        with open("./dataset/cache/imagenet_idx2class.json", "r") as f:
            idx2class = json.load(f)
        for key, value in self.targets.items():
            self.targets[key] = idx2class[str(value)].split(",")[0].strip().split(" ")[0].strip()
