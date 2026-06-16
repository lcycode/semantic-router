import os

import torch
from tqdm import tqdm

from dataset.base import AttackDataset
from models.base import VisualLanguageModel
from utils.constraint import Constraint


class SORTAttacker:
    """SORT (Semantic-Aware Universal Perturbation) attacker using MI-FGSM optimization."""

    def __init__(
        self,
        model: VisualLanguageModel,
        constraint: Constraint,
        lr: float = 0.01,
        on_normalized: bool = True,
        momentum: float = 0.9,
        bound: tuple = (0, 1),
        epsilon: tuple = (0, 1),
        image_size: tuple = (336, 336),
        alpha: float = 1.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.model = model
        self.constraint = constraint
        self.lr = lr
        self.momentum = momentum
        self.on_normalized = on_normalized
        self.bound = bound
        self.pert_bound = self.epsilon = epsilon
        self.image_size = (1, 3, image_size[0], image_size[1])
        self.alpha = alpha
        self.dtype = self.model.dtype
        self.pert = torch.rand(self.image_size, dtype=self.dtype)
        mask = self.constraint.get_mask(self.image_size)
        self.device = device
        if self.on_normalized:
            self.pert = self.model.image_preprocess(self.pert)
            if self.pert.ndim == 4:
                self.constraint.get_mask(self.pert.shape)
            else:
                self.constraint._mask = self.model.image_preprocess(mask, False)
            self.bound = self._compute_normalized_bounds(bound)
            self.pert_bound = self._compute_normalized_bounds(epsilon)
        self.velocity = torch.zeros_like(self.pert, dtype=torch.float32)
        self.pert, self.velocity = self.pert.to(device), self.velocity.to(device)

    def _compute_normalized_bounds(self, bound):
        lower, upper = bound
        min_values = lower * torch.ones(self.image_size)
        max_values = upper * torch.ones(self.image_size)
        min_values = self.model.image_preprocess(min_values).to(self.device)
        max_values = self.model.image_preprocess(max_values).to(self.device)
        return (min_values, max_values)

    def clip_to_bounds(self, image: torch.Tensor, bound):
        batch = image.shape[0] // self.pert.shape[0]
        if not self.on_normalized:
            return torch.clip(image, *bound)
        lower, upper = bound
        lower = lower.repeat((batch,) + (1,) * (image.ndim - 1))
        upper = upper.repeat((batch,) + (1,) * (image.ndim - 1))
        return torch.clip(image, lower, upper)

    def apply_perturbation_to_batch(self, item: dict):
        inputs = {k: v.to(self.device) for k, v in item["inputs"].items()}
        pixel_values = inputs["pixel_values"]
        if self.on_normalized:
            pixel_values = self.constraint(pixel_values, self.pert)
            pixel_values = self.clip_to_bounds(pixel_values, self.bound)
        else:
            image = item["images"].to(self.device)
            adv_images = self.constraint(image, self.pert)
            adv_images = self.clip_to_bounds(adv_images, self.bound)
            pixel_values = self.model._preprocess(adv_images)
        inputs["pixel_values"] = pixel_values.to(self.dtype)
        return inputs

    def momentum_update(self, grad):
        self.velocity = self.momentum * self.velocity + grad / (torch.norm(grad, p=1) + 1e-5)
        self.pert = self.pert - self.lr * self.velocity.sign()
        self.pert = self.clip_to_bounds(self.pert, self.pert_bound)

    def train_step(self, dataloader) -> dict:
        total_loss = 0
        total_ce_loss, total_margin_loss = 0, 0
        dataset: AttackDataset = dataloader.dataset
        target_dict = {k: v for k, v in dataset.target_dict.items()}
        self.pert = self.pert.to(self.device).detach().requires_grad_()

        def _compute_loss(logits, labels, targets):
            targets = targets.cuda()
            weight_ce = torch.ones_like(targets).view(-1)
            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
            ce_loss = loss_fn(logits.view(-1, logits.shape[-1]), targets.view(-1))
            ce_loss = (ce_loss * weight_ce).mean()

            prob = logits
            margin_loss = torch.tensor(0.0, device=self.device)
            margin = torch.tensor(0.1, device=self.device)
            for key, val in target_dict.items():
                neg_mask = [i != key for i in labels]
                if not any(neg_mask):
                    continue
                prob_mask = prob[neg_mask].view(-1, logits.shape[-1])
                anchor_prob = prob_mask[torch.arange(prob_mask.shape[0]), targets[neg_mask].view(-1)]
                neg_prob = prob_mask[torch.arange(prob_mask.shape[0]), val * sum(neg_mask)]
                margin_term = (neg_prob - anchor_prob + margin).clip(min=0).mean()
                margin_loss += margin_term
            margin_loss = margin_loss / len(target_dict)

            loss = ce_loss + self.alpha * margin_loss

            nonlocal total_ce_loss, total_margin_loss
            total_ce_loss += ce_loss.item()
            total_margin_loss += margin_loss.item()
            return loss

        for item in dataloader:
            self.pert = self.pert.detach().requires_grad_()
            inputs = self.apply_perturbation_to_batch(item)
            logits = self.model.calc_logits(inputs, item["targets"])
            loss = _compute_loss(logits, item["labels"], item["targets"])
            grad = torch.autograd.grad(loss, self.pert)[0]
            self.momentum_update(grad)
            total_loss += loss.item()
        return {
            "loss": total_loss / len(dataloader),
            "ce_loss": total_ce_loss / len(dataloader),
            "margin_loss": total_margin_loss / len(dataloader),
        }

    @torch.no_grad()
    def evaluate(self, dataloader, max_new_tokens=5):
        processor = self.model.processor
        preds, targets = [], []
        for item in tqdm(dataloader, desc="Evaluating"):
            target_tokens = processor.batch_decode(item["targets"], skip_special_tokens=True)
            inputs = self.apply_perturbation_to_batch(item)
            pixel_values = self.model.inverse_preprocess(inputs["pixel_values"]).mean(dim=0, keepdim=True)
            inputs["pixel_values"] = self.model._preprocess(pixel_values)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
            output = output[:, inputs["input_ids"].shape[-1] :]
            pred = processor.batch_decode(output, skip_special_tokens=True)
            preds += pred
            targets += target_tokens

        return preds, targets

    def save_checkpoint(self, filename="./save/perturbation.pth", config=None):
        dirpath = os.path.dirname(filename)
        os.makedirs(dirpath, exist_ok=True)
        data = {
            "perturbation": self.pert.detach().cpu(),
            "velocity": self.velocity.detach().cpu(),
        }
        if config is not None:
            data["config"] = config.asdict()
        torch.save(data, filename)
