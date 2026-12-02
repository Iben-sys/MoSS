"""
MoSS: Multimodal Sparse Stacking for pedestrian crossing prediction.

Reference implementation of Algorithm 1 (training) and Algorithm 2 (inference) of:

    I. Benkabou, A. Ali Pacha, B. Hammi, S. Dhelim,
    "Multimodal Stacking on Frozen Visual Representations for Road Safety:
     Parallel Inference and Frame Selection".

Equation numbers in the comments (Eq. x) refer to the paper.

Level-0 : one Random Forest M_k per frame k, trained independently   (Eq. 6-7)
Level-1 : L1-regularized (LASSO) logistic regression trained on the
          out-of-bag predictions of the forests                      (Eq. 9-11)
Frame selection : only the frames with a non-zero coefficient are kept,
          K = {k : beta_k != 0}                                       (Algorithm 1, step 3)
"""

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class MoSS:
    """Multimodal Sparse Stacking classifier.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees of each frame-specific Random Forest.
    max_depth : int, default=12
        Maximum depth of the trees.
    min_samples_leaf : int, default=2
        Minimum number of samples in a leaf.
    max_features : str, int or float, default='sqrt'
        Number of features considered at each split.
    C : float, default=0.1
        Inverse regularization strength of the LASSO meta-model.
        It plays the role of lambda in Eq. (10): a smaller C gives a larger
        lambda, hence fewer selected frames.
    threshold : float, default=0.5
        Decision threshold tau of Eq. (12).
    n_jobs : int, default=-1
        Number of parallel jobs (-1 uses all the cores).
    random_state : int or None, default=42
        Seed of the Random Forests.

    Default parameters are used unless specified otherwise.

    Input format
    ------------
    X : array of shape (n_pedestrians, n_frames, n_features)
        X[i, k] is the feature vector x_i^k of pedestrian i at frame k, i.e. the
        concatenation of the frozen backbone features of the crop (C), the pose
        keypoints (P) and, for PIE, the vehicle speed (S)  (Eq. 7).
    y : array of shape (n_pedestrians,)
        1 if the pedestrian crosses, 0 otherwise.

    Attributes (after fit)
    ----------------------
    selected_frames_ : ndarray
        Indices of the frames kept by the LASSO meta-model (the set K).
    coef_ : ndarray of shape (|K|,)
        Non-zero coefficients beta_k of the meta-model.
    intercept_ : float
        Bias beta_0 of the meta-model.
    """

    def __init__(
        self,
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        max_features="sqrt",
        C=0.1,
        threshold=0.5,
        n_jobs=-1,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.C = C
        self.threshold = threshold
        self.n_jobs = n_jobs
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Algorithm 1: training
    # ------------------------------------------------------------------
    def fit(self, X, y):
        """Train the base models and the LASSO meta-model (Algorithm 1)."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        if X.ndim != 3:
            raise ValueError("X must have shape (n_pedestrians, n_frames, n_features).")
        n_samples, self.n_frames_, _ = X.shape

        # Step 1 - Level-0: one Random Forest M_k per frame k (Eq. 6).
        # Each M_k only depends on the features of its own frame, so the
        # n models are independent of each other.
        forests = []
        Z_oob = np.zeros((n_samples, self.n_frames_))
        for k in range(self.n_frames_):
            M_k = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                bootstrap=True,
                oob_score=True,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            M_k.fit(X[:, k, :], y)
            forests.append(M_k)
            # Out-of-bag Level-1 input (Eq. 11): for pedestrian i, average
            # prediction of the trees that did not see i during training.
            Z_oob[:, k] = self._oob_predictions(M_k, y)

        # Step 2 - Level-1: LASSO logistic regression on the out-of-bag
        # predictions, minimizing the L1-regularized cross-entropy (Eq. 9-10).
        self.meta_model_ = LogisticRegression(penalty="l1", solver="liblinear", C=self.C)
        self.meta_model_.fit(Z_oob, y)

        # Step 3 - Frame selection: K = {k : beta_k != 0}.
        beta = self.meta_model_.coef_.ravel()
        self.selected_frames_ = np.flatnonzero(beta != 0)
        if self.selected_frames_.size == 0:
            raise RuntimeError("The LASSO meta-model discarded every frame; increase C.")
        self.coef_ = beta[self.selected_frames_]
        self.intercept_ = float(self.meta_model_.intercept_[0])

        # Only the base models of the selected frames are kept.
        self.base_models_ = [forests[k] for k in self.selected_frames_]
        return self

    @staticmethod
    def _oob_predictions(forest, y):
        """Out-of-bag crossing probability of each training pedestrian (Eq. 11)."""
        z = forest.oob_decision_function_[:, 1]
        # A pedestrian drawn in every bootstrap sample has no out-of-bag
        # prediction (NaN). This is very rare with 100 trees; the class prior
        # is used in that case.
        return np.where(np.isnan(z), y.mean(), z)

    # ------------------------------------------------------------------
    # Algorithm 2: inference
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        """Crossing probability p_hat_i = P(y_i = 1 | x_i)  (Eq. 1, 8).

        X can contain all the observed frames, shape (l, n_frames, d), or only
        the selected frames, shape (l, |K|, d), in the order of
        `selected_frames_`. In the second case, the discarded frames never
        need to be encoded by the backbone.

        Returns an array of shape (l, 2): [P(y=0), P(y=1)].
        """
        self._check_is_fitted()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError("X must have shape (n_pedestrians, n_frames, n_features).")
        if X.shape[1] == self.n_frames_:
            X = X[:, self.selected_frames_, :]
        elif X.shape[1] != len(self.selected_frames_):
            raise ValueError(
                f"X must contain the {self.n_frames_} observed frames or the "
                f"{len(self.selected_frames_)} selected frames."
            )

        # Level-0: z_i^k = M_k(x_i^k) for k in K only (Eq. 6). The models are
        # independent, so they are evaluated in parallel.
        Z = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(M_k.predict_proba)(X[:, j, :])
            for j, M_k in enumerate(self.base_models_)
        )
        Z = np.column_stack([z[:, 1] for z in Z])

        # Level-1: p_hat_i = sigma(beta_0 + sum_{k in K} beta_k z_i^k)  (Eq. 8, 10).
        p = 1.0 / (1.0 + np.exp(-(self.intercept_ + Z @ self.coef_)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        """Binary decision y_hat_i = 1 if p_hat_i >= tau, 0 otherwise (Eq. 12)."""
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def _check_is_fitted(self):
        if not hasattr(self, "base_models_"):
            raise RuntimeError("This MoSS model is not fitted yet; call fit() first.")
