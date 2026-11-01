"""Z0-Z3 feature spaces as sklearn Pipelines (to be implemented; see PRD "模型与特征变换")."""
from sklearn.pipeline import Pipeline


def make_pipeline(model_name: str, space: str, reg_value: float) -> Pipeline:
    """model_name in {ridge, knn, mlp}; space in {Z0, Z1, Z2, Z3}; reg_value = alpha / k."""
    raise NotImplementedError("Z0-Z3 pipelines are not implemented yet")
