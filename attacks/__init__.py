from attacks.base import SORTAttacker
from config.config import Config
from utils.constraint import Constraint


def create_attacker(cfg: Config, model) -> SORTAttacker:
    constraint = Constraint(
        cfg.attack_mode,
        frame_width=cfg.frame_width,
        patch_size=cfg.patch_size,
        image_size=cfg.image_size,
        rand_enhance=cfg.rand_enhance,
    )
    attacker = SORTAttacker(
        model,
        constraint,
        cfg.lr,
        cfg.on_normalized,
        bound=cfg.bound,
        epsilon=cfg.epsilon,
        alpha=cfg.attack_alpha,
        image_size=cfg.image_size,
    )
    return attacker
