"""Component adapters. Import in the model process, before building the model."""


def register_oot():
    """Module imports execute each vLLM decorator once per interpreter."""
    from . import activation, embedding, gdn, linear, norm, vision  # noqa: F401
