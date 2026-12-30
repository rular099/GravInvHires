"""Strict runtime configuration. Templates from the design brief are not runnable inputs."""

from dataclasses import asdict, dataclass
from pathlib import Path
import yaml
from .data.conditions import NoiseSpec


@dataclass(frozen=True)
class Config:
    route: str
    profile: str
    target_kind: str
    microbatch: int
    effective_batch: int
    lr: float
    weight_decay: float
    warmup: int
    max_epochs: int | None
    max_steps: int | None
    every_epochs: int | None
    every_steps: int | None
    patience: int = 15
    seed: int = 1729
    mode: str = "gz_only"
    noise_gz: float = 0.05
    noise_gradient: float = 0.5
    endpoint_sigma: float = 0.001
    heun_steps: int = 16
    ema: float = 0.999
    clip: float = 1.0
    precision: str = "float32"
    posterior_samples: int = 32
    posterior_every: int = 10000
    checkpoint_every: int = 250
    min_available_gib: float = 20
    min_free_vram_gib: float = 10
    min_free_disk_gib: float = 15

    spectrum: bool = False  # legacy tapered auxiliary experiment
    gravity_input: str = "spatial"

    @property
    def grid(self):
        return self.route in {"b0", "b1", "b2"}

    @property
    def experiment(self):
        suffix = {"spatial": "", "fourier": "_fullfft", "joint": "_joint"}
        return self.route + ("_gzfft" if self.spectrum else suffix[self.gravity_input])

    def __post_init__(self):
        if type(self.spectrum) is not bool or (
            self.spectrum and (self.mode != "gz_only" or self.route not in {"b0", "acode"})
        ):
            raise ValueError("gz spectrum is available for A-code and B0 gz_only runs only")
        if self.gravity_input not in ("spatial", "fourier", "joint"):
            raise ValueError("unknown gravity representation")
        if self.gravity_input != "spatial" or self.route in {"b1", "b2"}:
            if not self.grid or self.mode != "gz_only" or self.spectrum or self.seed != 1729:
                raise ValueError("matrix requires single seed, C2 grids and gz only")
        expected = {
            "acode": ("C3-code", "generator_parameters"),
            "b0": ("C2", "absolute_density"),
            "b1": ("C2", "absolute_density"),
            "b2": ("C2", "absolute_density"),
            "projection": ("C2", "projection"),
        }
        if (self.profile, self.target_kind) != expected.get(self.route):
            raise ValueError("denied condition or target policy")
        if self.precision != "float32" or self.microbatch < 1 or self.effective_batch % self.microbatch:
            raise ValueError("unsupported precision or batch configuration")
        if (self.max_epochs or 0) + (self.max_steps or 0) <= 0 or bool(self.every_steps) == bool(
            self.every_epochs
        ):
            raise ValueError("invalid training limits")
        if any(
            v <= 0
            for v in (
                self.effective_batch,
                self.patience,
                self.checkpoint_every,
                self.posterior_every,
                self.posterior_samples,
                self.lr,
                self.clip,
                self.min_available_gib,
                self.min_free_vram_gib,
                self.min_free_disk_gib,
            )
        ):
            raise ValueError("invalid resource or solver limits")
        if self.mode not in ("conditions_only", "gz_only", "derived_from_noisy_gz", "independent_joint"):
            raise ValueError("invalid gravity mode")
        if self.heun_steps < 1 or not 0 <= self.endpoint_sigma < 1 or not 0 < self.ema < 1:
            raise ValueError("solver or EMA")

    def noise(self):
        return NoiseSpec(
            self.mode,
            self.noise_gz,
            self.noise_gradient,
            *((0.0, 0.0) if self.profile == "C3-code" else (20.0, 10.0)),
        )

    def resolve(self):
        return dict(
            **asdict(self),
            noise=asdict(self.noise()),
            spectral_input=dict(
                source="obs.field[:,0] after noise and centering",
                method="rfft2_ortho",
                independent_observation=False,
                window="cosine_20_cells_weighted_center" if self.spectrum else None,
                frequency_unit="cycles/km",
                max_radial_frequency=0.25 if self.spectrum else None,
                features=["compressed_real", "compressed_imag", "log_amplitude", "fx", "fy"],
            )
            if self.spectrum or self.gravity_input != "spatial"
            else None,
            grid_zyx=[30, 200, 200],
            spacing_xyz_m=[1000] * 3,
            observation_z_m=-100,
            physics="legacy_800_v1",
            oracle=False,
            loss="latent FM + 0.1 * mean conditional Laplace detail NLL"
            if self.route == "b2"
            else "conditional FM"
            if self.grid
            else "active joint NLL",
            architecture={
                "b1": dict(
                    global_yx=[128, 128],
                    modes=[16, 16],
                    width=64,
                    blocks=4,
                    global_pad=26,
                    local_width=48,
                    dilations=[1, 2, 4, 1, 2, 4],
                    core=128,
                    halo=32,
                    tile_policy="all core pixels once",
                ),
                "b2": dict(
                    latent_zyx=[30, 100, 100],
                    codec="mean_normalized_haar_2x2",
                    details="conditional_factorized_laplace",
                    minimum_scale_kg_m3=0.5,
                    detail_nll_weight=0.1,
                    detail_seed_offset=2000003,
                ),
            }.get(self.route),
            posterior_draw_batch=8 if self.route in ("b1", "b2") else 1,
            sampler_nfe=2 * self.heun_steps if self.grid else None,
            prior="existing_gempy_10000",
            seafloor="supplied_generator_depth",
            rho_normalization=[2500, 500],
            training_seeds=[self.seed] if self.grid else [1729, 2718, 3141],
            decoder={
                "acode": "compact_analytic_s1",
                "projection": "single_stack_bspline_v1",
                "b0": "Heun",
                "b1": "Heun_tiled",
                "b2": "Heun_latent_with_stochastic_details",
            }[self.route],
            extra_physics_loss_weight=0.0,
        )

    @classmethod
    def read(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text()))
