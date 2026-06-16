from abc import ABC, abstractmethod

import torch
from torchvision import transforms


class VisualLanguageModel(ABC):
    @abstractmethod
    def __init__(self, device="auto", torch_dtype="float16", **kwargs):
        pass

    @property
    @abstractmethod
    def processor(self):
        pass

    @property
    @abstractmethod
    def model(self):
        pass

    @property
    @abstractmethod
    def model_id(self):
        pass

    @property
    def dtype(self):
        return self.model.dtype

    @property
    def mean(self):
        return torch.tensor(self.processor.image_processor.image_mean)

    @property
    def std(self):
        return torch.tensor(self.processor.image_processor.image_std)

    @property
    def transform(self):
        return None

    def resize_image(self, image):
        crop_size = self.processor.image_processor.crop_size
        return transforms.Resize((crop_size["height"], crop_size["width"]))(image)

    def calc_logits(self, inputs: dict, targets: torch.Tensor):
        output = self.model(**inputs)
        len_target = targets.shape[-1]
        logits = output.logits[..., -len_target - 1 : -1, :].contiguous()
        return logits

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def generate_inputs(self, image, questions, *, targets=None, generation=True):
        prompts = []
        for q in questions:
            conv = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": q}, {"type": "image"}],
                },
            ]
            conversation = self.processor.apply_chat_template(conv, add_generation_prompt=generation)
            prompts.append(conversation)
        inputs = self.processor(images=image, text=prompts, return_tensors="pt", padding=True, do_rescale=False)
        if targets is None:
            return inputs, None
        inputs["input_ids"] = torch.cat([inputs["input_ids"], targets], dim=-1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.int64)
        label_ids = inputs["input_ids"].clone()
        label_ids[:, : -targets.shape[-1]] = -100
        return inputs, label_ids

    def image_preprocess(self, image, do_normalize=True):
        return self.processor.image_processor(image, return_tensors="pt", do_rescale=False, do_normalize=do_normalize)[
            "pixel_values"
        ]
