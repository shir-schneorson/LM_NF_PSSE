

class SEOptimizer:
    """Common interface of the state estimators."""
    def __init__(self, **kwargs):
        pass

    def __call__(self, x0, z, v, slk_bus, h_ac, nb):
        raise NotImplementedError
