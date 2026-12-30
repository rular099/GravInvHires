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
    if cfg.route == "b1":
        from .b_tiled import B1

        return B1(enc, sigma_end=cfg.endpoint_sigma)
    if cfg.route == "b2":
        from .b_latent import B2

        return B2(enc, sigma_end=cfg.endpoint_sigma)
    raise ValueError(cfg.route)
