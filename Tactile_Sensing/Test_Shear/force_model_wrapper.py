"""
force_model_wrapper.py

Defines ScaledMLPRegressor: a thin wrapper bundling a fitted StandardScaler
with a fitted MLPRegressor behind a single .predict(X) call.

WHY THIS FILE EXISTS ON ITS OWN:
joblib/pickle does not store a class's code -- it stores a reference to
WHERE the class lives (its module import path) and reconstructs the object
by re-importing that path when loading. If ScaledMLPRegressor were defined
inside train_force_model.py, the saved bundle would point at
"train_force_model.ScaledMLPRegressor". Any other script trying to load that
bundle -- like New_live_classify.py -- would need that exact same import
path available, which it isn't unless it also imports train_force_model.
That mismatch is exactly what produces:

    AttributeError: Can't get attribute 'ScaledMLPRegressor' on
    <module '__main__' from '.../New_live_classify.py'>

By giving the class its own small module that BOTH train_force_model.py and
New_live_classify.py import, the class always resolves to the same path
("force_model_wrapper.ScaledMLPRegressor") on both the saving side and the
loading side, regardless of which script is doing the loading.

Keep this file in the same folder as both train_force_model.py and
New_live_classify.py.
"""

import warnings


class ScaledMLPRegressor:
    """
    Wraps a fitted StandardScaler and a fitted MLPRegressor so downstream
    inference code can call .predict(X) directly on raw (unscaled) feature
    rows, without needing to know scaling happens at all.
    """

    def __init__(self, scaler, mlp):
        self.scaler = scaler
        self.mlp = mlp

    def predict(self, X):
        # Live inference passes a plain numpy array (no column names), while
        # the scaler was fit on a pandas DataFrame during training. sklearn
        # warns about this mismatch even though it's harmless here -- the
        # column ORDER is still guaranteed correct via feature_order in the
        # bundle, there's just no name metadata attached at inference time.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning,
                                     module="sklearn")
            X_scaled = self.scaler.transform(X)
            return self.mlp.predict(X_scaled)