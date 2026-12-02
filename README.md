# MoSS: Multimodal Sparse Stacking for Pedestrian Crossing Prediction

Reference implementation of the algorithm proposed in:

> **Multimodal Stacking on Frozen Visual Representations for Road Safety: Parallel Inference and Frame Selection**
> Ikram Benkabou, Adda Ali Pacha, Badis Hammi, Sahraoui Dhelim

MoSS predicts whether a pedestrian will cross the road from an observation of n frames.
Feature extraction is decoupled from prediction: frozen pretrained models encode the
pedestrian crops, and a lightweight stacking ensemble performs the prediction.

- **Level-0:** one Random Forest per frame, trained independently. The models do not
  depend on each other and can be evaluated in parallel.
- **Level-1:** a LASSO (L1-regularized) logistic regression combines the out-of-bag
  predictions of the forests.
- **Frame selection:** the frames with a zero LASSO coefficient are discarded, so their
  base models are not evaluated and their crops do not need to be encoded at inference.

## Installation

```bash
pip install -r requirements.txt
```

## Datasets

The experiments of the paper use the two following public benchmarks.

- **JAAD** (Joint Attention in Autonomous Driving): https://github.com/ykotseruba/JAAD
- **PIE** (Pedestrian Intention Estimation): https://github.com/aras62/PIE

## Usage

```python
from moss import MoSS

model = MoSS()                       # default parameters
model.fit(X_train, y_train)          # Algorithm 1

print(model.selected_frames_)        # frames kept by the LASSO meta-model (set K)

p = model.predict_proba(X_test)[:, 1]   # crossing probability (Eq. 8)
y_pred = model.predict(X_test)          # decision with threshold tau (Eq. 12)
```

**Input format**

| Variable | Shape | Description |
|---|---|---|
| `X` | `(n_pedestrians, n_frames, n_features)` | `X[i, k]` is the feature vector of pedestrian *i* at frame *k*: frozen backbone features of the crop (C), pose keypoints (P) and, for PIE, vehicle speed (S), concatenated. |
| `y` | `(n_pedestrians,)` | `1` if the pedestrian crosses, `0` otherwise. |

At inference, `X` can contain all the observed frames or only the selected frames
(in the order of `model.selected_frames_`).
