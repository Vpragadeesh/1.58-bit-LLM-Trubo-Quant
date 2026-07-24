from turboquant import TurboQuantConfig


TURBOQUANT_PROFILES = {
    "turboquant_k8v4": TurboQuantConfig(
        num_bits=6, polar_bits=4, qjl_bits=2,
        group_size=4, codebook_size=256,
    ),
    "turboquant_4bit_nc": TurboQuantConfig(
        num_bits=4, polar_bits=3, qjl_bits=1,
        group_size=4, codebook_size=128,
    ),
    "turboquant_k8v3": TurboQuantConfig(
        num_bits=5, polar_bits=3, qjl_bits=2,
        group_size=4, codebook_size=256,
    ),
    "turboquant_3bit": TurboQuantConfig(
        num_bits=3, polar_bits=2, qjl_bits=1,
        group_size=4, codebook_size=256,
    ),
}


def get_turboquant_config(profile: str) -> TurboQuantConfig:
    if profile in TURBOQUANT_PROFILES:
        return TURBOQUANT_PROFILES[profile]
    raise ValueError(f"Unknown TurboQuant profile: {profile}. "
                     f"Available: {list(TURBOQUANT_PROFILES.keys())}")
