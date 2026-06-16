import os
import random

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from attacks import create_attacker
from config import Config
from dataset import AttackDataset, collate_fn, load_dataset
from models import load_model


def get_dataloader(
    name: str,
    sample_id: list,
    targets: dict[str],
    split="val",
    shuffle=True,
    batch_size=5,
    transform=None,
    processor=None,
    eval=False,
    image_size=(448, 448),
):
    dataset = load_dataset(name, split=split, transform=transform, image_size=image_size)
    dataset = Subset(dataset, sample_id)
    dataset = AttackDataset(dataset, targets, processor, eval=eval)
    dataloader = DataLoader(dataset, batch_size, shuffle, collate_fn=collate_fn, num_workers=4)
    return dataloader


def main():
    cfg = Config()
    model = load_model()
    dataloader = get_dataloader(
        cfg.dataset_name,
        cfg.sample_id,
        cfg.targets,
        split=cfg.split,
        batch_size=cfg.batch_size,
        processor=model.processor,
        transform=model.transform,
        image_size=cfg.image_size,
    )
    attacker = create_attacker(cfg, model)
    if cfg.resume_file is not None:
        print("Resume from:", cfg.resume_file)
        attacker.pert = torch.load(cfg.resume_file)["perturbation"].to("cuda")
        attacker.velocity = torch.load(cfg.resume_file)["velocity"].to("cuda")
    print("Save Dir:", cfg.save_dir)
    try:
        with tqdm(range(1, 1 + cfg.epoch)) as pbar:
            for i in pbar:
                loss = attacker.train_step(dataloader)
                pbar.set_postfix({"loss": f"{loss['loss']:.2f}", "ce": f"{loss['ce_loss']:.2f}", "margin": f"{loss['margin_loss']:.2f}"})
                if i % 100 == 0:
                    attacker.save_checkpoint(f"{cfg.save_dir}/{str(i)}.pth", cfg)
    finally:
        attacker.save_checkpoint(f"{cfg.save_dir}/perturbation.pth", cfg)


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
