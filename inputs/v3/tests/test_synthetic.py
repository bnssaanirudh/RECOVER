import numpy as np
from recover_mts.sim.synthetic import SyntheticProcessBackend
from recover_mts.data.episodes import generate_episode, flatten_episode_frame
from recover_mts.models.bilinear import BilinearModel

def test_backend_and_model():
    b=SyntheticProcessBackend(noise_std=0.0)
    df=generate_episode(b,seed=1,fault_id=0,severity=0.5,onset=8,horizon=20)
    flat=flatten_episode_frame(df)
    X=flat[[c for c in flat.columns if c.startswith("x")]].to_numpy()
    U=flat[[c for c in flat.columns if c.startswith("u")]].to_numpy()
    Y=flat[[c for c in flat.columns if c.startswith("y")]].to_numpy()
    mdl=BilinearModel(alpha=1e-6).fit(X,U,Y)
    pred=mdl.predict_next(X[:2],U[:2])
    assert pred.shape==(2,6)
