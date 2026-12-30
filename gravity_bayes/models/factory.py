from .encoder import Encoder


def build(cfg, scales):
    enc = Encoder(
        scales,
        use_background=cfg.route == "acode",
        spectrum=cfg.spectrum,
        gravity_input=cfg.gravity_input,
    )
    if cfg.route == "acode":
        from .a_code import ACode

        return ACode(enc)
    if cfg.route == "projection":
        from .a_projection import AProjection

        return AProjection(enc)
    if cfg.route == "b0":
        from .b_grid import B0

        return B0(enc, sigma_end=cfg.endpoint_sigma)
    raise ValueError(cfg.route)
