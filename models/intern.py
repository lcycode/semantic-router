import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from models.base import VisualLanguageModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InternVL3(VisualLanguageModel):
    model_id = "OpenGVLab/InternVL3-8B"

    def __init__(self, device="auto", torch_dtype=torch.bfloat16):
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True, use_fast=False)

        self._model = AutoModel.from_pretrained(
            self.model_id, torch_dtype=torch_dtype, trust_remote_code=True, device_map="auto"
        ).eval()

        self.img_context_token_id = self._tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self._model.img_context_token_id = self.img_context_token_id
        self._processor = InternVLProcessor(self._tokenizer, torch_dtype=torch_dtype)
        self.eos_token_id = self._tokenizer.eos_token_id

    @classmethod
    def _preprocess(cls, image):
        process_fn = T.Compose(
            [
                T.Resize(448, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop((448, 448)),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return process_fn(image)

    @classmethod
    def inverse_preprocess(cls, image):
        process_fn = T.Compose(
            [
                T.Normalize(
                    mean=[-IMAGENET_MEAN[i] / IMAGENET_STD[i] for i in range(3)],
                    std=[1 / IMAGENET_STD[i] for i in range(3)],
                ),
            ]
        )
        return process_fn(image)

    @property
    def processor(self):
        return self._processor

    @property
    def model(self):
        return self._model

    def generate(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids")
        kwargs.pop("image_flags", None)
        output = super().generate(*args, **kwargs, eos_token_id=self.eos_token_id, pad_token_id=self.eos_token_id)
        output = torch.cat([input_ids, output], dim=-1)
        return output


class ImageProcessor:
    def __init__(self, input_size=448):
        self.image_mean = IMAGENET_MEAN
        self.image_std = IMAGENET_STD
        self.input_size = input_size
        self.crop_size = {"height": input_size, "width": input_size}
        self.resize = T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC)
        self.normalize = T.Normalize(mean=self.image_mean, std=self.image_std)

    def __call__(self, images, return_tensors="pt", do_rescale=False, do_normalize=True, do_resize=True):
        assert images.shape[-2] < 500 and images.shape[-1] < 500, (
            "Input images should smaller than 500x500, otherwise the preprocessing needs to be modified according to the official implementation."
        )
        if do_rescale:
            images = T.functional.rescale(images, scale=1.0 / 255.0)
        if do_resize:
            images = self.resize(images)
        if do_normalize:
            images = self.normalize(images)
        images = images.unsqueeze(0) if images.ndim == 3 else images

        return {"pixel_values": images}


class InternVLProcessor:
    def __init__(self, tokenizer, torch_dtype=torch.bfloat16):
        self.tokenizer = tokenizer
        self.system_message = "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"
        self.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>\n".strip())
        self.num_image_token = 256

        self.image_processor = ImageProcessor()
        self.torch_dtype = torch_dtype

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def __call__(
        self,
        images: torch.Tensor,
        text: list,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        do_rescale=False,
        do_normalize=True,
        do_resize=True,
    ):
        pixel_values = self.image_processor(
            images, return_tensors=return_tensors, do_rescale=do_rescale, do_normalize=do_normalize, do_resize=do_resize
        )["pixel_values"]

        IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
        IMG_START_TOKEN = "<img>"
        IMG_END_TOKEN = "</img>"
        num_patches = 1
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
        query = [t.replace("<image>", image_tokens, 1) for t in text]
        inputs = self.tokenizer(query, return_tensors=return_tensors, padding=padding, padding_side=padding_side)
        inputs["pixel_values"] = pixel_values.to(images.device).to(self.torch_dtype)
        inputs["image_flags"] = torch.ones(pixel_values.shape[0], 1)
        inputs = inputs.to(images.device)
        return inputs

    def apply_chat_template(self, prompt, add_generation_prompt=True):
        conv = [
            [
                {"role": "system", "content": self.system_message},
                {"role": c["role"], "content": "<image>\n" + c["content"][0]["text"]},
            ]
            for p in prompt
            for c in p
        ]
        conversation = self.tokenizer.apply_chat_template(
            conv, add_generation_prompt=add_generation_prompt, tokenize=False
        )
        return conversation
