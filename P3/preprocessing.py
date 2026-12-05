import torch 
import torch.nn.functional as F

import numpy as np
from scipy.signal import savgol_filter

T = 0
X = 1
Y = 2

def _resample(raw, frequency, n):
    t, xy = (raw[:, T] - raw[0, T]), raw[:, [X, Y]]
    step, duration = 1.0 / frequency, t[-1]
    steps = int(torch.floor(duration / step).item()) + 1

    resampled = raw.zeros((steps, 3))
    resampled[:, T] = torch.arange(steps, device=raw.device, dtype=raw.dtype) * step

    r = torch.searchsorted(t.contiguous(), resampled[:, T]).clamp(1, len(t) - 1)
    l = r - 1
    alpha = ((resampled[:, T] - t[l]) / (t[r] - t[l])).unsqueeze(-1)

    resampled[:, [X, Y]] = torch.lerp(xy[l], xy[r], alpha)

    return F.interpolate(
        resampled.T.unsqueeze(0), 
        size=n,
        mode="linear",
        align_corners=True
    ).squeeze(0).T



def _features(samples, length, order):
    xy = samples[:, [X, Y]]

    velocity = savgol_filter(
        xy,
        window_length=length,
        polyorder=order,
        deriv=1,
        delta=1.0,
        axis=0
    )

    acceleration = savgol_filter(
        xy,
        window_length=length,
        polyorder=order,
        deriv=2,
        delta=1.0,
        axis=0
    )

    speed = np.linalg.norm(velocity, axis=-1)

    vx = velocity[:, X]
    vy = velocity[:, Y]

    theta = np.unwrap(np.arctan2(vy, vx))

    curvature = savgol_filter(
        theta,
        window_length=length,
        polyorder=order,
        deriv=1,
        delta=1.0
    )

    curvature = np.clip(curvature, -2, 2)

    features = np.concatenate(
        [xy, velocity, acceleration, speed[:, None],curvature[:, None]], 
        axis=1
    )

    return features

    
def _preprocess_trajectory(raw_trajectory):
    
    pass