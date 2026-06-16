from typing import TypedDict

import torch


class VisionData(TypedDict):
    image: torch.Tensor
    label: str | int
    question: str
    answer: str


def generate_inputs(images, questions, targets, processor, eval=False, generation=True):
    prompt = []
    questions = [questions] if isinstance(questions, str) else questions
    for q in questions:
        conv = [
            {
                "role": "user",
                "content": [{"type": "text", "text": q}, {"type": "image"}],
            },
        ]
        prompt.append(conv)
    conversation = processor.apply_chat_template(prompt, add_generation_prompt=generation)
    # the image has already rescaled to [0, 1]
    inputs = processor(
        images=images, text=conversation, return_tensors="pt", padding=True, padding_side="left", do_rescale=False
    )
    if targets is None:
        return inputs, None
    targets = torch.tensor(targets)
    if targets.ndim == 1:
        targets = targets.unsqueeze(0)
    if not eval:
        inputs["input_ids"] = torch.cat([inputs["input_ids"], targets], dim=-1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.int64)
        label_ids = inputs["input_ids"].clone()
        label_ids[:, : -targets.shape[-1]] = -100
    else:
        label_ids = torch.full_like(inputs["input_ids"], -100)

    return inputs, label_ids


class AttackDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, targets: dict[str] | None = None, processor=None, eval=False):
        self.dataset = dataset
        self.target_dict = targets.copy() if targets is not None else {}
        self.eval = eval
        # calc fixed target tokens for target_dict, which map original label to target label
        if processor is not None:
            tokenizer = processor.tokenizer
            eos_token_ids = tokenizer.eos_token_ids
            for original, target in self.target_dict.items():
                if not isinstance(target, str):
                    continue
                target_ids = tokenizer(target, add_special_tokens=False).input_ids
                self.target_dict[original] = target_ids + [eos_token_ids]
            # pad target_dict values to max length
            max_len = max([len(v) for v in self.target_dict.values()])
            for original, target in self.target_dict.items():
                self.target_dict[original] = target + [eos_token_ids] * (max_len - len(target))
        else:
            self.target_dict = {k: [v] for k, v in self.target_dict.items()}

        # preload attack dataset to memory and calculate input_ids and label_ids
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        item = next(iter(dataloader))
        self.images, self.labels, self.questions = item["image"], item["label"], item["question"]
        self.targets = [self.target_dict[label] for label in item["label"]]

        self.inputs, self.label_ids = [], []
        if processor is not None:
            datasize = len(self.targets)
            inputs, label_ids = generate_inputs(self.images, self.questions, self.targets, processor, eval=self.eval)
            self.label_ids = []
            self.inputs = []
            for i in range(datasize):
                self.label_ids.append(label_ids[i : i + 1])
                input_item = {}
                for k, v in inputs.items():
                    batch_size = v.shape[0] // datasize
                    start_idx, end_idx = batch_size * i, batch_size * (i + 1)
                    input_item[k] = v[start_idx:end_idx]
                self.inputs.append(input_item)
        else:
            self.inputs = [{"pixel_values": img.unsqueeze(dim=0)} for img in self.images]
            self.label_ids = torch.tensor(self.targets).view(-1, 1)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return {
            "image": self.images[idx],
            "label": self.labels[idx],
            "target": self.targets[idx],
            "inputs": self.inputs[idx],
            "label_ids": self.label_ids[idx],
            "question": self.questions[idx],
        }
