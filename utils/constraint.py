import torch


class Constraint:
    """Perturbation shape constraint: controls where the perturbation is applied (frame/patch/pixel/corner)."""

    def __init__(
        self,
        mode: str = "frame",
        *,
        frame_width: int = 6,
        patch_size: tuple = (20, 20),
        patch_location: tuple = (0, 0),
        image_size: tuple = (336, 336),
        rand_enhance: float = 0,
        ref_size: tuple = (300, 300),
    ) -> None:
        self.mode = mode.lower()
        self.patch_size = patch_size
        self.patch_location = patch_location
        self.frame_width = frame_width * image_size[0] // ref_size[0]
        self.patch_size = (
            patch_size[0] * image_size[0] // ref_size[0],
            patch_size[1] * image_size[1] // ref_size[1],
        )
        self.image_size = image_size
        self.rand_enhance = rand_enhance
        self._mask: torch.Tensor = self.get_mask((1, 3, image_size[0], image_size[1]))

    def get_mask(self, shape) -> torch.Tensor:
        if self.mode == "pixel":
            self._mask = torch.ones(shape)
        elif self.mode == "patch":
            self._mask = torch.zeros(shape)
            x, y = self.patch_location
            w, h = self.patch_size
            self._mask[..., y : y + h, x : x + w] = 1
        elif self.mode == "frame":
            self._mask = torch.ones(shape)
            w = self.frame_width
            h = self.frame_width
            self._mask[..., w:-w, h:-h] = 0
        elif self.mode == "corner":
            self._mask = torch.zeros(shape)
            w, h = self.patch_size
            self._mask[..., :w, :h] = 1
            self._mask[..., -w:, -h:] = 1
            self._mask[..., :w, -h:] = 1
            self._mask[..., -w:, :h] = 1
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        return self._mask

    def apply_perturbation(self, image: torch.Tensor, perturbation: torch.Tensor):
        r = (image.shape[0] // self._mask.shape[0],) + (1,) * (image.ndim - 1)
        perturb = perturbation.repeat(r).to(image.device)
        _mask = self._mask.repeat(r).to(image.device)
        if self.mode == "pixel":
            perturbed_image = image + perturb
        else:
            perturbed_image = image * (1 - _mask) + perturb * _mask
        return perturbed_image

    def __call__(self, image, perturbation):
        _image = image.clone()
        pert_ratio = (torch.rand(1) < self.rand_enhance).to(image.device).float()
        _image = _image + 0.1 * torch.randn_like(_image) * pert_ratio
        adv = self.apply_perturbation(_image, perturbation)
        return adv
