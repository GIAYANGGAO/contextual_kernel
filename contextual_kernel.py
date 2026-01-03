import numpy as np
from math import cos, sin
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# --- NEW: Neural Tangents / JAX imports ---
import jax.numpy as jnp
from neural_tangents import stax

import os
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

# Optional progress bar
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ============================================================
# 1. KCBS qutrit construction (experimental Ui from Um et al.)
# ============================================================

# Basis: |1>, |2>, |3>  ↔  e1, e2, e3
ket3 = np.array([0.0, 0.0, 1.0], dtype=complex)


def R1(theta, phi):
    """
    R1(theta, phi) in Appendix B:
      acts on subspace {|1>, |3>}.

      R1 = [[ cos(theta/2),        0,        -i e^{i(phi+pi/2)} sin(theta/2)],
            [      0        ,        1,                         0           ],
            [ -i e^{-i(phi+pi/2)} sin(theta/2), 0,  cos(theta/2)           ]]
    """
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    phase = np.exp(1j * (phi + np.pi / 2.0))

    return np.array([
        [c,                  0.0,          -1j * phase * s],
        [0.0,                1.0,                      0.0],
        [-1j * np.conj(phase) * s, 0.0,                c  ],
    ], dtype=complex)


def R2(theta, phi):
    """
    R2(theta, phi) in Appendix B:
      acts on subspace {|2>, |3>}.

      R2 = [[ 1,                 0,                        0           ],
            [ 0,   cos(theta/2), -i e^{i(phi+pi/2)} sin(theta/2)],
            [ 0, -i e^{-i(phi+pi/2)} sin(theta/2), cos(theta/2)]]
    """
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    phase = np.exp(1j * (phi + np.pi / 2.0))

    return np.array([
        [1.0,                0.0,                      0.0],
        [0.0,                c,          -1j * phase * s],
        [0.0, -1j * np.conj(phase) * s,               c  ],
    ], dtype=complex)


# Table II: Ui = R1(theta1_i, phi1_i) R2(theta2_i, phi2_i)
Ui_params = [
    # (theta1_i, phi1_i,     theta2_i,  phi2_i)
    (0.531 * np.pi,  np.pi, 0.066 * np.pi, 0.0      ),  # U1
    (0.442 * np.pi,  0.0,   0.328 * np.pi, 0.0      ),  # U2
    (0.191 * np.pi,  np.pi, 0.506 * np.pi, np.pi    ),  # U3
    (0.104 * np.pi,  np.pi, 0.526 * np.pi, 0.0      ),  # U4
    (0.377 * np.pi,  0.0,   0.404 * np.pi, np.pi    ),  # U5
]

Us = []
vs = []
for theta1, phi1, theta2, phi2 in Ui_params:
    Ui = R1(theta1, phi1) @ R2(theta2, phi2)   # R2 first, then R1
    Us.append(Ui)
    v = Ui.conj().T @ ket3                    # |v_i> = U_i^\dagger |3>
    v = v / np.linalg.norm(v)                 # normalize (just in case)
    vs.append(v)

# Projectors Π_i = |v_i><v_i|
Pis = [np.outer(v, v.conj()) for v in vs]

# Dichotomic observables A_i = I - 2 Π_i (eigenvalues ±1)
As = [np.eye(3, dtype=complex) - 2 * Pi for Pi in Pis]

# KCBS contexts (same as before, 0-based indices)
contexts = [(0, 1), (2, 1), (2, 3), (4, 3), (4, 0), (0, 0)]

def rho_pure(psi):
    """Density matrix for pure qutrit state |psi>."""
    psi = np.asarray(psi, dtype=complex).reshape(3, 1)
    return psi @ psi.conj().T

def sequential_correlator(rho, i, j, Pis_use=None, As_use=None):
    """
    Sequential correlator <A_i A_j>:
      1. Projective measurement of A_i with eigenvalues ±1
      2. Projective measurement of A_j on post-measurement state

    Pis_use, As_use allow rotated measurement sets; if None, use global Pis, As.
    """
    if Pis_use is None:
        Pis_use = Pis
    if As_use is None:
        As_use = As

    Pi = Pis_use[i]
    A_j = As_use[j]
    I = np.eye(3)

    # Projectors onto eigenvalues of A_i: -1 -> Pi, +1 -> I - Pi
    P_minus = Pi
    P_plus = I - Pi

    corr = 0.0
    for a, P in [(-1.0, P_minus), (1.0, P_plus)]:
        Pa = np.trace(P @ rho).real  # P(a_i)
        if Pa < 1e-12:
            continue
        rho_a = P @ rho @ P / Pa              # post-measurement state
        exp_Aj = np.trace(A_j @ rho_a).real   # E[A_j | a_i]
        corr += a * Pa * exp_Aj               # contribution
    return corr

# ============================================================
# 2. 4-parameter qutrit state and feature map Φ_KCBS
# ============================================================

def psi_from_params(theta1, theta2, phi1, phi2):
    """
    Experimental parametrization of a general qutrit state:

        |psi> = R2(theta2, phi2) R1(theta1, phi1) |3>

    where R1 rotates in {|1>, |3>} and R2 in {|2>, |3>}.
    """
    # |3> in the {|1>, |2>, |3>} basis
    ket3 = np.array([0.0, 0.0, 1.0], dtype=complex)

    U = R1(theta1, phi1) @ R2(theta2, phi2)
    psi = U @ ket3
    return psi  # shape (3,), normalized by construction

def kcb_features_for_x(x, Pis_use=None, As_use=None):
    """
    x = (θ1, θ2, φ1, φ2)  →  Φ_KCBS(x) ∈ R^6
    containing sequential correlators for the 6 KCBS contexts.

    Pis_use, As_use allow rotated measurements; if None, use global KCBS ones.
    """
    theta1, theta2, phi1, phi2 = x

    # Use the experimental 4-parameter qutrit state
    psi = psi_from_params(theta1, theta2, phi1, phi2)
    rho = rho_pure(psi)

    feats = []
    for i, j in contexts:
        feats.append(
            sequential_correlator(rho, i, j, Pis_use=Pis_use, As_use=As_use)
        )

    return np.array(feats, dtype=float)

def chi_kcbs_from_features(feats):
    """
    KCBS functional:
      χ_KCBS = <A1A2> + <A3A2> + <A3A4> + <A5A4> + <A5A1> - <A1A1>
    Assuming feats = [<A1A2>, <A3A2>, <A3A4>, <A5A4>, <A5A1>, <A1A1>].
    """
    coeffs = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
    return float(np.dot(coeffs, feats))

# ============================================================
# 2b. Random rotations and randomness metric
# ============================================================

def random_unitary_3(rng):  ### check the Linear Algebra done Right again for further clarification on cancelling the phase in R matrix
    """
    Haar-random 3x3 unitary via QR decomposition of complex Gaussian matrix.
    """
    Z = (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) / np.sqrt(2.0)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    phases = d / np.abs(d)
    U = Q @ np.diag(phases.conj())
    return U

def rotate_measurements(U, Pis_base=None):
    """
    Rotate a set of projectors by a unitary U: Π_i' = U Π_i U^†.
    Returns (Pis_rot, As_rot).
    """
    if Pis_base is None:
        Pis_base = Pis
    Pis_rot = [U @ Pi @ U.conj().T for Pi in Pis_base]
    As_rot = [np.eye(3) - 2 * Pi_r for Pi_r in Pis_rot]
    return Pis_rot, As_rot

def kcbs_rotation_randomness(Pis_rot, Pis_base=None):
    """
    Figure of merit: how much the rotated projectors differ from the original ones.

    We use overlaps:
      overlap_i = Tr(Π_i Π_i')
    for rank-1 projectors this is in [0,1]. 1 means 'no change'.

    We define:
      avg_overlap = mean_i overlap_i
      randomness  = 1 - avg_overlap
    """
    if Pis_base is None:
        Pis_base = Pis

    overlaps = [np.trace(P0 @ P1).real for P0, P1 in zip(Pis_base, Pis_rot)]
    avg_overlap = float(np.mean(overlaps))
    randomness = 1.0 - avg_overlap
    return {
        "overlaps": np.array(overlaps),
        "avg_overlap": avg_overlap,
        "randomness": randomness,
    }

# ============================================================
# 3. Dataset: inputs (θ1, θ2, φ1, φ2), labels from KCBS bound
# ============================================================

def generate_dataset_4d(n_samples=2000, noise=0.0, seed=0,
                        B_nc=-4.0, delta=0.1,
                        Pis_use=None, As_use=None):
    """
    Input:   (θ1, θ2, φ1, φ2) sampled uniformly over
             θ1, θ2 ∈ [0, π/2],  φ1, φ2 ∈ [0, 2π).

    For each parameter tuple x = (θ1, θ2, φ1, φ2):
      1. Build the qutrit state |ψ(x)> using psi_from_params.
      2. Compute the 6 KCBS sequential correlators Φ_KCBS(x).
      3. Form χ_KCBS from these correlators.

    Label:   y = +1  ("contextual")     if χ_KCBS < B_nc - δ
             y = -1  ("non/weak")      otherwise.
    """
    rng = np.random.default_rng(seed)

    # Sample 4D classical parameters
    theta1s = rng.uniform(0.0, 0.5 * np.pi, size=n_samples)
    theta2s = rng.uniform(0.0, 0.5 * np.pi, size=n_samples)
    phi1s   = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    phi2s   = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)

    # X_classical now has shape (N, 4)
    X_classical = np.stack([theta1s, theta2s, phi1s, phi2s], axis=1)

    features_q = np.zeros((n_samples, len(contexts)))
    chis = np.zeros(n_samples)

    for idx, (th1, th2, ph1, ph2) in enumerate(X_classical):
        # kcb_features_for_x must already be updated to accept 4 params:
        #   x = (theta1, theta2, phi1, phi2)
        feats = kcb_features_for_x((th1, th2, ph1, ph2),
                                   Pis_use=Pis_use, As_use=As_use)
        features_q[idx] = feats
        chis[idx] = chi_kcbs_from_features(feats)

    # Contextual vs non/weak labels
    y = np.where(chis < B_nc - delta, 1, -1)

    # Optional label noise
    if noise > 0.0:
        flip_mask = rng.random(size=n_samples) < noise
        y[flip_mask] *= -1

    X_qutrit = features_q
    return X_classical, X_qutrit, y, chis, B_nc, delta


# generate_dataset_2d = generate_dataset_4d

# ============================================================
# Helper: class degeneracy + contextual accuracy + param counts
# ============================================================

def class_counts(y):
    y = np.asarray(y)
    labels, counts = np.unique(y, return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist()))

def has_min_per_class(y, min_count=2):
    y = np.asarray(y)
    labels, counts = np.unique(y, return_counts=True)
    return (len(labels) >= 2) and (counts.min() >= min_count)


def has_two_classes(y):
    """Return True if y contains at least two distinct labels."""
    return len(np.unique(y)) >= 2


def contextual_accuracy(y_true, y_pred, positive_label=1):
    """
    accuracy_on_contextuality:
      (# correct predictions among y==positive_label)
      / (# points with y==positive_label).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = (y_true == positive_label)
    n_pos = np.sum(mask)
    if n_pos == 0:
        return float("nan")
    return accuracy_score(y_true[mask], y_pred[mask])


def svm_num_params(clf):
    """
    parameter count for an SVM classifier:

        n_params = (# support vectors) + (# bias terms)
    """
    if hasattr(clf, "n_support_"):
        n_sv = int(np.sum(clf.n_support_))
    elif hasattr(clf, "support_"):
        n_sv = int(len(clf.support_))
    else:
        n_sv = 0

    n_bias = getattr(clf, "intercept_", np.empty((0,))).size
    return n_sv + n_bias


def mlp_num_params(clf, input_dim):
    """
    Parameter count for sklearn MLPClassifier:

      sum over layers of (n_in * n_out + n_out)
    """
    layer_sizes = [input_dim] + list(clf.hidden_layer_sizes) + [clf.n_outputs_]
    n_params = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        n_params += n_in * n_out   # weights
        n_params += n_out          # biases
    return n_params


class OnlineStats:
    """Welford online mean/std for multiple metrics."""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        x = float(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    def finalize(self):
        if self.n < 2:
            return self.mean, 0.0
        var = self.M2 / self.n  # population std (matches your earlier code)
        return self.mean, var ** 0.5


# ============================================================
# 4. Training helpers (qutrit, RBF, poly)
# ============================================================

def train_qutrit_kernel_svm(X_q_train, y_train, X_q_test, y_test, C=1.0):
    """
    SVM with qutrit kernel K(x,x') = Φ_KCBS(x) · Φ_KCBS(x').
    Use kernel='precomputed' with Gram matrices.
    """
    K_train = X_q_train @ X_q_train.T
    K_test = X_q_test @ X_q_train.T

    clf = SVC(kernel="precomputed", C=C)
    clf.fit(K_train, y_train)

    y_pred_train = clf.predict(K_train)
    y_pred_test = clf.predict(K_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test = contextual_accuracy(y_test, y_pred_test)
    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test


def train_qutrit_kernel_svm_with_chi(
    X_c_train, y_train, X_c_test, y_test,
    avg_measurement_sets,
    C=1.0,
):
    """
    Qutrit kernel with χ, *averaged over a list of rotated measurement sets*.

    avg_measurement_sets: list of (Pis_rot, As_rot),
      each corresponding to a unitary U_k acting on the base KCBS projectors.

    For each sample x and each rotation k:

        feats_k(x) = Φ_KCBS^{(U_k)}(x) ∈ R^6
        chi_k(x)   = χ_KCBS^{(U_k)}(x) ∈ R

    We build the concatenated feature vector

        tildeΦ(x) = (1/√K) * [ feats_1(x), chi_1(x), ..., feats_K(x), chi_K(x) ]

    and use the linear kernel K(x,x') = tildeΦ(x) · tildeΦ(x').
    """
    assert avg_measurement_sets is not None and len(avg_measurement_sets) > 0
    K_avg = len(avg_measurement_sets)
    d_per = len(contexts) + 1      # 6 correlators + 1 χ
    d_tot = K_avg * d_per

    def build_features(X_c):
        n = X_c.shape[0]
        F = np.zeros((n, d_tot), dtype=float)

        for idx, x in enumerate(X_c):
            feat_vec = np.zeros(d_tot, dtype=float)
            offset = 0
            for (Pis_rot, As_rot) in avg_measurement_sets:
                feats = kcb_features_for_x(x, Pis_use=Pis_rot, As_use=As_rot)
                chi_val = chi_kcbs_from_features(feats)
                feat_vec[offset:offset + len(contexts)] = feats
                feat_vec[offset + len(contexts)] = chi_val
                offset += d_per
            # scale to implement 1/K average via dot product
            feat_vec /= np.sqrt(K_avg)
            F[idx] = feat_vec
        return F

    Xq_train = build_features(X_c_train)
    Xq_test  = build_features(X_c_test)

    K_train = Xq_train @ Xq_train.T
    K_test  = Xq_test @ Xq_train.T

    clf = SVC(kernel="precomputed", C=C)
    clf.fit(K_train, y_train)

    y_pred_train = clf.predict(K_train)
    y_pred_test  = clf.predict(K_test)

    acc_train     = accuracy_score(y_train, y_pred_train)
    acc_test      = accuracy_score(y_test,  y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test  = contextual_accuracy(y_test,  y_pred_test)

    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test


def train_classical_rbf_svm(X_c_train, y_train, X_c_test, y_test,
                            C=1.0, gamma=1.0):
    clf = SVC(kernel="rbf", C=C, gamma=gamma)
    clf.fit(X_c_train, y_train)
    y_pred_train = clf.predict(X_c_train)
    y_pred_test = clf.predict(X_c_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test = contextual_accuracy(y_test, y_pred_test)
    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test

def train_classical_poly_svm(X_c_train, y_train, X_c_test, y_test,
                             C=1.0, degree=3, coef0=1.0):
    clf = SVC(kernel="poly", C=C, degree=degree, coef0=coef0)
    clf.fit(X_c_train, y_train)
    y_pred_train = clf.predict(X_c_train)
    y_pred_test = clf.predict(X_c_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test = contextual_accuracy(y_test, y_pred_test)
    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test

# ============================================================
# 4b. ReLU NTK for fully-connected net (Neural Tangents)
# ============================================================

def build_fc_relu_kernel(depth, sigma_w2=2.0, sigma_b2=0.0):
    """
    Build an infinite-width fully-connected ReLU network in Neural Tangents.

    depth = number of hidden layers.
    sigma_w2, sigma_b2 are weight/bias variances.
    """
    W_std = np.sqrt(sigma_w2)
    b_std = np.sqrt(sigma_b2)

    layers = [stax.Flatten()]
    for _ in range(depth):
        layers += [
            stax.Dense(1024, W_std=W_std, b_std=b_std),
            stax.Relu(),
        ]
    layers += [stax.Dense(1, W_std=W_std, b_std=b_std)]

    _, _, kernel_fn = stax.serial(*layers)
    return kernel_fn

def train_ntk_svm(X_c_train, y_train, X_c_test, y_test,
                  depth=1, C=1.0, sigma_w2=2.0, sigma_b2=0.0):
    """
    Train SVM with ReLU NTK kernel (infinite-width FC net) of given depth,
    using Neural Tangents.
    """
    kernel_fn = build_fc_relu_kernel(depth, sigma_w2=sigma_w2, sigma_b2=sigma_b2)

    X_train_jnp = jnp.asarray(X_c_train, dtype=jnp.float32)
    X_test_jnp  = jnp.asarray(X_c_test,  dtype=jnp.float32)

    K_train = np.asarray(kernel_fn(X_train_jnp, X_train_jnp).ntk)
    K_test  = np.asarray(kernel_fn(X_test_jnp,  X_train_jnp).ntk)

    clf = SVC(kernel="precomputed", C=C)
    clf.fit(K_train, y_train)

    y_pred_train = clf.predict(K_train)
    y_pred_test  = clf.predict(K_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test  = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test  = contextual_accuracy(y_test, y_pred_test)

    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test

def ntk_grid_predictions(clf, X_train, grid_points,
                         depth=1, sigma_w2=2.0, sigma_b2=0.0):
    """
    Compute ReLU NTK predictions on a grid using Neural Tangents.
    """
    kernel_fn = build_fc_relu_kernel(depth, sigma_w2=sigma_w2, sigma_b2=sigma_b2)

    X_train_jnp = jnp.asarray(X_train,     dtype=jnp.float32)
    grid_jnp    = jnp.asarray(grid_points, dtype=jnp.float32)

    K_grid = np.asarray(kernel_fn(grid_jnp, X_train_jnp).ntk)
    y_grid = clf.predict(K_grid)
    return y_grid

# ============================================================
# 4c. Sigmoidal (erf-like) NNGP kernels with tunable α (Neural Tangents)
# ============================================================

def build_fc_erf_kernel(depth, alpha=1.0,
                        sigma_w2=1.0, sigma_b2=0.0):
    """
    Build an infinite-width fully-connected Erf network in Neural Tangents.

    We want φ(z) ~ erf(α z). We encode α by scaling the weight std.
    """
    base_W_std = np.sqrt(sigma_w2)
    b_std      = np.sqrt(sigma_b2)

    W_std = base_W_std * alpha

    layers = [stax.Flatten()]
    for _ in range(depth):
        layers += [
            stax.Dense(1024, W_std=W_std, b_std=b_std),
            stax.Erf(),   # φ(z) = erf(z)
        ]
    layers += [stax.Dense(1, W_std=W_std, b_std=b_std)]

    _, _, kernel_fn = stax.serial(*layers)
    return kernel_fn


def train_sigmoidal_nngp_svm(X_c_train, y_train, X_c_test, y_test,
                             depth=1, alpha=1.0,
                             C=1.0, sigma_w2=1.0, sigma_b2=0.0):
    """
    SVM with sigmoidal (erf-like) NNGP kernel for given depth and α,
    using Neural Tangents.
    """
    kernel_fn = build_fc_erf_kernel(depth, alpha=alpha,
                                    sigma_w2=sigma_w2, sigma_b2=sigma_b2)

    X_train_jnp = jnp.asarray(X_c_train, dtype=jnp.float32)
    X_test_jnp  = jnp.asarray(X_c_test,  dtype=jnp.float32)

    K_train = np.asarray(kernel_fn(X_train_jnp, X_train_jnp).nngp)
    K_test  = np.asarray(kernel_fn(X_test_jnp,  X_train_jnp).nngp)

    clf = SVC(kernel="precomputed", C=C)
    clf.fit(K_train, y_train)

    y_pred_train = clf.predict(K_train)
    y_pred_test  = clf.predict(K_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test  = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test  = contextual_accuracy(y_test, y_pred_test)
    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test


def sigmoidal_grid_predictions(clf, X_train, grid_points,
                               depth=1, alpha=1.0,
                               sigma_w2=1.0, sigma_b2=0.0):
    """
    Grid predictions for sigmoidal NNGP kernel using Neural Tangents.
    """
    kernel_fn = build_fc_erf_kernel(depth, alpha=alpha,
                                    sigma_w2=sigma_w2, sigma_b2=sigma_b2)

    X_train_jnp = jnp.asarray(X_train,     dtype=jnp.float32)
    grid_jnp    = jnp.asarray(grid_points, dtype=jnp.float32)

    K_grid = np.asarray(kernel_fn(grid_jnp, X_train_jnp).nngp)
    y_grid = clf.predict(K_grid)
    return y_grid

# ============================================================
# 4d. Finite-width MLPs (feature-learning regime)
# ============================================================

def train_mlp_classifier(X_train, y_train, X_test, y_test,
                         hidden_layer_sizes=(256, 256),
                         activation="relu",
                         alpha=1e-4,
                         max_iter=500,
                         random_state=0):
    """
    Finite-width MLP using sklearn's MLPClassifier.
    """
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    y_pred_train = clf.predict(X_train)
    y_pred_test  = clf.predict(X_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test  = accuracy_score(y_test, y_pred_test)
    acc_ctx_train = contextual_accuracy(y_train, y_pred_train)
    acc_ctx_test  = contextual_accuracy(y_test, y_pred_test)
    return clf, acc_train, acc_test, acc_ctx_train, acc_ctx_test, y_pred_test

from sklearn.manifold import TSNE

# ============================================================
# 5. One experiment on one dataset (KCBS or rotated)
# ============================================================



def _run_one_accepted_rotation_job(
    job_idx,
    n_samples,
    noise,
    B_nc,
    delta,
    avg_measurement_sets,
    seed_base=10000,
    max_U_tries=10_000,
    max_dataset_tries_per_U=50,
    min_count_per_class=2,
):
    """
    One worker job:
    - sample Haar U
    - for this U, regenerate dataset until labels are usable for stratified split
      (>=2 classes AND each class has at least 2 samples)
    - if can't after many dataset tries, resample U
    """
    rng = np.random.default_rng(seed_base + job_idx)

    for U_try in range(1, max_U_tries + 1):
        U = random_unitary_3(rng)
        Pis_rot, As_rot = rotate_measurements(U)
        rnd_info = kcbs_rotation_randomness(Pis_rot)

        # --- regenerate dataset for the SAME U until label counts are OK ---
        ok = False
        for ds_try in range(1, max_dataset_tries_per_U + 1):
            seed_ds = seed_base + 500_000 + 10_000 * job_idx + 97 * U_try + ds_try

            X_c_r, X_q_r, y_r, chis_r, B_r, d_r = generate_dataset_4d(
                n_samples=n_samples,
                noise=noise,
                seed=seed_ds,
                B_nc=B_nc,
                delta=delta,
                Pis_use=Pis_rot,
                As_use=As_rot,
            )

            if has_min_per_class(y_r, min_count=min_count_per_class):
                ok = True
                break

        if not ok:
            # couldn't get a usable dataset for this U -> resample U
            continue

        # Run evaluation (NO PLOTS in worker)
        ds_name = f"kcbs_rot_{job_idx}"
        res_r = run_single_dataset_experiment(
            X_c_r, y_r, chis_r, B_r, d_r,
            dataset_name=ds_name,
            avg_measurement_sets=avg_measurement_sets,
            make_plots=False,
            verbose=False,
        )

        # If run_single_dataset_experiment still returns None for any reason, resample U
        if res_r is None:
            continue

        return res_r, rnd_info

    raise RuntimeError(f"[job {job_idx}] Failed to generate a valid dataset after {max_U_tries} unitary tries.")



def run_single_dataset_experiment(
    X_c, y, chis, B_nc, delta,
    dataset_name="kcbs",
    avg_measurement_sets=None,
    make_plots=True,
    verbose=True,
):
    """
    Run the full pipeline (all models + t-SNE-based plots) on a single dataset.
    t-SNE is applied to the original 4D qutrit parameters.

    Returns a dict 'results' with metrics for:
      - qutrit
      - qutrit_chi
      - rbf, poly
      - ntk1, ntk2, ntk3
      - nngp: all (alpha, depth) configs
      - mlp: all (activation, width) configs
    """

    # unique_classes = np.unique(y)
    # if len(unique_classes) < 2:
    #     if verbose:
    #         print("\n" + "="*70)
    #         print(f"[{dataset_name}] Skipping: dataset has only one class: {unique_classes}")
    #         print("="*70)
    #     return None

    # if verbose:
    #     print("\n" + "="*70)
    #     print(f"Running experiment on dataset: {dataset_name}")
    #     print("="*70)

    # --- Robust class check for stratify ---
    counts = class_counts(y)
    if (len(counts) < 2) or (min(counts.values()) < 2):
        if verbose:
            print("\n" + "="*70)
            print(f"[{dataset_name}] Skipping: degenerate/too-imbalanced labels for stratify. counts={counts}")
            print("="*70)
        return None


    # Train/test split only on classical parameters + labels.
    X_c_train_raw, X_c_test_raw, y_train, y_test = train_test_split(
        X_c, y, test_size=0.3, random_state=0, stratify=y
    )

    # Qutrit KCBS features using the *original* KCBS projectors (no rotation)
    X_q_train = np.array([kcb_features_for_x(x) for x in X_c_train_raw], dtype=float)
    X_q_test  = np.array([kcb_features_for_x(x) for x in X_c_test_raw],  dtype=float)

    # Standardize classical inputs for classical/NTK/NNGP/MLP
    scaler = StandardScaler()
    X_c_train = scaler.fit_transform(X_c_train_raw)
    X_c_test  = scaler.transform(X_c_test_raw)
    input_dim = X_c_train.shape[1]  # = 4 now

    # ------------------ Qutrit kernel SVM (fixed KCBS) ------------------
    (
        q_clf,
        q_acc_train, q_acc_test,
        q_ctx_train, q_ctx_test,
        y_q_test_pred
    ) = train_qutrit_kernel_svm(
        X_q_train, y_train, X_q_test, y_test, C=1.0
    )
    n_params_q = svm_num_params(q_clf)
    if verbose:
        print(f"Qutrit kernel SVM:   "
              f"train acc = {q_acc_train:.3f}, "
              f"test acc = {q_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {q_ctx_test:.3f}, "
              f"n_params = {n_params_q}")

    # ------------------ Qutrit+chi kernel SVM (averaged over random unitaries) ------------------
    (
        q_chi_clf,
        q_chi_acc_train, q_chi_acc_test,
        q_chi_ctx_train, q_chi_ctx_test,
        y_q_chi_test_pred
    ) = train_qutrit_kernel_svm_with_chi(
        X_c_train_raw, y_train, X_c_test_raw, y_test,
        avg_measurement_sets=avg_measurement_sets,
        C=1.0,
    )
    n_params_q_chi = svm_num_params(q_chi_clf)
    if verbose:
        print(f"Qutrit+chi (avg) SVM: "
              f"train acc = {q_chi_acc_train:.3f}, "
              f"test acc = {q_chi_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {q_chi_ctx_test:.3f}, "
              f"n_params = {n_params_q_chi}")

    # ------------------ Classical RBF / poly ------------------
    (
        rbf_clf,
        rbf_acc_train, rbf_acc_test,
        rbf_ctx_train, rbf_ctx_test,
        y_rbf_test_pred
    ) = train_classical_rbf_svm(
        X_c_train, y_train, X_c_test, y_test, C=1.0, gamma=1.0
    )
    n_params_rbf = svm_num_params(rbf_clf)
    if verbose:
        print(f"Classical RBF SVM:   "
              f"train acc = {rbf_acc_train:.3f}, "
              f"test acc = {rbf_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {rbf_ctx_test:.3f}, "
              f"n_params = {n_params_rbf}")

    (
        poly_clf,
        poly_acc_train, poly_acc_test,
        poly_ctx_train, poly_ctx_test,
        y_poly_test_pred
    ) = train_classical_poly_svm(
        X_c_train, y_train, X_c_test, y_test, C=1.0, degree=3, coef0=1.0
    )
    n_params_poly = svm_num_params(poly_clf)
    if verbose:
        print(f"Classical poly SVM:  "
              f"train acc = {poly_acc_train:.3f}, "
              f"test acc = {poly_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {poly_ctx_test:.3f}, "
              f"n_params = {n_params_poly}")

    # ------------------ ReLU NTK SVMs (depth 1, 2, 3) ---------------------
    (
        ntk1_clf,
        ntk1_acc_train, ntk1_acc_test,
        ntk1_ctx_train, ntk1_ctx_test,
        y_ntk1_test_pred
    ) = train_ntk_svm(
        X_c_train, y_train, X_c_test, y_test, depth=1, C=1.0
    )
    n_params_ntk1 = svm_num_params(ntk1_clf)
    if verbose:
        print(f"ReLU NTK (depth=1):  "
              f"train acc = {ntk1_acc_train:.3f}, "
              f"test acc = {ntk1_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {ntk1_ctx_test:.3f}, "
              f"n_params = {n_params_ntk1}")

    (
        ntk2_clf,
        ntk2_acc_train, ntk2_acc_test,
        ntk2_ctx_train, ntk2_ctx_test,
        y_ntk2_test_pred
    ) = train_ntk_svm(
        X_c_train, y_train, X_c_test, y_test, depth=2, C=1.0
    )
    n_params_ntk2 = svm_num_params(ntk2_clf)
    if verbose:
        print(f"ReLU NTK (depth=2):  "
              f"train acc = {ntk2_acc_train:.3f}, "
              f"test acc = {ntk2_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {ntk2_ctx_test:.3f}, "
              f"n_params = {n_params_ntk2}")

    (
        ntk3_clf,
        ntk3_acc_train, ntk3_acc_test,
        ntk3_ctx_train, ntk3_ctx_test,
        y_ntk3_test_pred
    ) = train_ntk_svm(
        X_c_train, y_train, X_c_test, y_test, depth=3, C=1.0
    )
    n_params_ntk3 = svm_num_params(ntk3_clf)
    if verbose:
        print(f"ReLU NTK (depth=3):  "
              f"train acc = {ntk3_acc_train:.3f}, "
              f"test acc = {ntk3_acc_test:.3f}, "
              f"acc_on_contextuality(test) = {ntk3_ctx_test:.3f}, "
              f"n_params = {n_params_ntk3}")

    # ------------------ Sigmoidal NNGP: sweep α and depth -----------------
    alpha_tanh = np.sqrt(np.pi) / 2.0  # ≈ 0.886
    alpha_values = [0.2, 0.5, alpha_tanh, 1.0, 2.0, 3.0, 5.0, 10.0, 50, 100]
    depths = [1, 2, 3]

    if verbose:
        print("\nSigmoidal NNGP kernel sweep over α and depth:")

    sig_results = {}
    for alpha in alpha_values:
        for depth in depths:
            (
                clf_sig,
                acc_tr, acc_te,
                ctx_tr, ctx_te,
                y_sig_test_pred
            ) = train_sigmoidal_nngp_svm(
                X_c_train, y_train, X_c_test, y_test,
                depth=depth, alpha=alpha, C=1.0
            )
            n_params_sig = svm_num_params(clf_sig)
            sig_results[(alpha, depth)] = {
                "clf": clf_sig,
                "y_test_pred": y_sig_test_pred,
                "acc_train": acc_tr,
                "acc_test": acc_te,
                "ctx_train": ctx_tr,
                "ctx_test": ctx_te,
                "n_params": n_params_sig,
            }
            if verbose:
                tag = " (≈ tanh)" if abs(alpha - alpha_tanh) < 1e-3 else ""
                print(
                    f"  alpha={alpha:5.3f}{tag}, depth={depth}: "
                    f"train acc = {acc_tr:.3f}, "
                    f"test acc = {acc_te:.3f}, "
                    f"acc_on_contextuality(test) = {ctx_te:.3f}, "
                    f"n_params = {n_params_sig}"
                )

    # ------------------ Finite-width MLPs (feature-learning) --------------
    widths = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    activations = ["relu", "tanh", "logistic"]

    mlp_clfs = {}
    mlp_acc_tr = {}
    mlp_acc_te = {}
    mlp_ctx_tr = {}
    mlp_ctx_te = {}
    mlp_y_test_pred = {}
    mlp_n_params = {}

    if verbose:
        print("\nFinite-width MLPs (feature-learning):")

    for i_act, act in enumerate(activations):
        for i_w, w in enumerate(widths):
            key = (act, w)
            (
                clf,
                acc_tr, acc_te,
                ctx_tr, ctx_te,
                y_pred_test
            ) = train_mlp_classifier(
                X_c_train, y_train, X_c_test, y_test,
                hidden_layer_sizes=(w, w),
                activation=act,
                alpha=1e-4,
                max_iter=5000,
                random_state=10 + 10*i_act + i_w,
            )
            n_params_mlp = mlp_num_params(clf, input_dim)
            mlp_clfs[key] = clf
            mlp_acc_tr[key] = acc_tr
            mlp_acc_te[key] = acc_te
            mlp_ctx_tr[key] = ctx_tr
            mlp_ctx_te[key] = ctx_te
            mlp_y_test_pred[key] = y_pred_test
            mlp_n_params[key] = n_params_mlp

            if verbose:
                print(f"  MLP {act:7s} ({w:4d},{w:4d}): "
                      f"train acc = {acc_tr:.3f}, "
                      f"test acc = {acc_te:.3f}, "
                      f"acc_on_contextuality(test) = {ctx_te:.3f}, "
                      f"n_params = {n_params_mlp}")

    # =======================================================
    # Collect metrics to return (including NNGP + MLP sweeps)
    # =======================================================

    nngp_results = {}
    for (alpha, depth), info in sig_results.items():
        name = f"nngp_alpha{alpha}_d{depth}"
        nngp_results[name] = {
            "alpha": alpha,
            "depth": depth,
            "train_acc": info["acc_train"],
            "test_acc": info["acc_test"],
            "ctx_test_acc": info["ctx_test"],
            "n_params": info["n_params"],
        }

    mlp_results = {}
    for (act, w), clf in mlp_clfs.items():
        name = f"mlp_{act}_w{w}"
        mlp_results[name] = {
            "activation": act,
            "width": w,
            "train_acc": mlp_acc_tr[(act, w)],
            "test_acc": mlp_acc_te[(act, w)],
            "ctx_test_acc": mlp_ctx_te[(act, w)],
            "n_params": mlp_n_params[(act, w)],
        }

    results = {
        "qutrit": {
            "train_acc": q_acc_train,
            "test_acc": q_acc_test,
            "ctx_test_acc": q_ctx_test,
            "n_params": n_params_q,
        },
        "qutrit_chi": {
            "train_acc": q_chi_acc_train,
            "test_acc": q_chi_acc_test,
            "ctx_test_acc": q_chi_ctx_test,
            "n_params": n_params_q_chi,
        },
        "rbf": {
            "train_acc": rbf_acc_train,
            "test_acc": rbf_acc_test,
            "ctx_test_acc": rbf_ctx_test,
            "n_params": n_params_rbf,
        },
        "poly": {
            "train_acc": poly_acc_train,
            "test_acc": poly_acc_test,
            "ctx_test_acc": poly_ctx_test,
            "n_params": n_params_poly,
        },
        "ntk1": {
            "train_acc": ntk1_acc_train,
            "test_acc": ntk1_acc_test,
            "ctx_test_acc": ntk1_ctx_test,
            "n_params": n_params_ntk1,
        },
        "ntk2": {
            "train_acc": ntk2_acc_train,
            "test_acc": ntk2_acc_test,
            "ctx_test_acc": ntk2_ctx_test,
            "n_params": n_params_ntk2,
        },
        "ntk3": {
            "train_acc": ntk3_acc_train,
            "test_acc": ntk3_acc_test,
            "ctx_test_acc": ntk3_ctx_test,
            "n_params": n_params_ntk3,
        },
        "nngp": nngp_results,
        "mlp": mlp_results,
    }

    # =======================================================
    # Plotting (t-SNE + overlays) ONLY if requested
    # =======================================================
    if make_plots:
        # t-SNE embedding of original 4D parameters (θ1, θ2, φ1, φ2) -> 2D
        X_params_all = np.vstack([X_c_train_raw, X_c_test_raw])

        tsne_params = TSNE(
            n_components=2,
            perplexity=30.0,
            learning_rate=200.0,
            metric="euclidean",
            random_state=0,
            init="pca",
        )
        Z_all = tsne_params.fit_transform(X_params_all)

        n_train = X_c_train_raw.shape[0]
        Z_train = Z_all[:n_train]
        Z_test  = Z_all[n_train:]

        cmap = plt.get_cmap("coolwarm")

        # ---------- Fig 1: Data + main SVMs in parameter t-SNE space ----------
        plt.figure(figsize=(18, 4))

        plt.subplot(1, 5, 1)
        plt.scatter(Z_train[:, 0], Z_train[:, 1], c=y_train,
                    edgecolor="k", s=10, alpha=0.5, cmap=cmap, label="Train")
        plt.scatter(Z_test[:, 0], Z_test[:, 1], c=y_test,
                    edgecolor="k", s=20, alpha=0.8, marker="^", cmap=cmap, label="Test")
        plt.title(f"True labels ({dataset_name}) in parameter t-SNE space")
        plt.xlabel("t-SNE1 (params)")
        plt.ylabel("t-SNE2 (params)")
        plt.legend(loc="upper right", fontsize=8)

        def overlay(panel_index, y_pred_test, title):
            plt.subplot(1, 5, panel_index)
            plt.scatter(Z_test[:, 0], Z_test[:, 1], c=y_test,
                        edgecolor="k", s=20, alpha=0.8, marker="^", cmap=cmap,
                        label="Test (true)")
            mis_idx = (y_pred_test != y_test)
            if np.any(mis_idx):
                plt.scatter(Z_test[mis_idx, 0], Z_test[mis_idx, 1],
                            facecolors="none", edgecolors="black",
                            s=60, linewidths=1.5, label="Misclassified")
            plt.title(title)
            plt.xlabel("t-SNE1 (params)")
            plt.ylabel("t-SNE2 (params)")
            plt.legend(loc="upper right", fontsize=8)

        overlay(2, y_q_test_pred,       "Qutrit kernel SVM")
        overlay(3, y_q_chi_test_pred,   "Qutrit+chi kernel SVM")
        overlay(4, y_rbf_test_pred,     "Classical RBF SVM")
        overlay(5, y_poly_test_pred,    "Classical poly SVM")

        plt.tight_layout()
        plt.show()

        # ---------- Fig 2: ReLU NTK depth 1,2,3 ----------
        plt.figure(figsize=(12, 4))

        def overlay_ntk(panel_index, y_pred_test, title):
            plt.subplot(1, 3, panel_index)
            plt.scatter(Z_test[:, 0], Z_test[:, 1], c=y_test,
                        edgecolor="k", s=20, alpha=0.8, marker="^", cmap=cmap,
                        label="Test (true)")
            mis_idx = (y_pred_test != y_test)
            if np.any(mis_idx):
                plt.scatter(Z_test[mis_idx, 0], Z_test[mis_idx, 1],
                            facecolors="none", edgecolors="black",
                            s=60, linewidths=1.5, label="Misclassified")
            plt.title(title)
            plt.xlabel("t-SNE1 (params)")
            plt.ylabel("t-SNE2 (params)")
            plt.legend(loc="upper right", fontsize=8)

        overlay_ntk(1, y_ntk1_test_pred, "ReLU NTK SVM (depth=1)")
        overlay_ntk(2, y_ntk2_test_pred, "ReLU NTK SVM (depth=2)")
        overlay_ntk(3, y_ntk3_test_pred, "ReLU NTK SVM (depth=3)")

        plt.tight_layout()
        plt.show()

        # ---------- Fig 3: Example sigmoidal NNGP kernels (alpha=1.0) ----------
        alpha_plot = 1.0
        y_sig1_test_pred = sig_results[(alpha_plot, 1)]["y_test_pred"]
        y_sig2_test_pred = sig_results[(alpha_plot, 2)]["y_test_pred"]
        y_sig3_test_pred = sig_results[(alpha_plot, 3)]["y_test_pred"]

        plt.figure(figsize=(12, 4))
        overlay_ntk(1, y_sig1_test_pred, f"Sigmoidal NNGP (erf, α={alpha_plot}, depth=1)")
        overlay_ntk(2, y_sig2_test_pred, f"Sigmoidal NNGP (erf, α={alpha_plot}, depth=2)")
        overlay_ntk(3, y_sig3_test_pred, f"Sigmoidal NNGP (erf, α={alpha_plot}, depth=3)")
        plt.tight_layout()
        plt.show()

        # ---------- Fig 4: tanh-like NNGP (alpha_tanh) ----------
        y_tanh1_test_pred = sig_results[(alpha_tanh, 1)]["y_test_pred"]
        y_tanh2_test_pred = sig_results[(alpha_tanh, 2)]["y_test_pred"]
        y_tanh3_test_pred = sig_results[(alpha_tanh, 3)]["y_test_pred"]

        plt.figure(figsize=(12, 4))
        overlay_ntk(1, y_tanh1_test_pred, f"tanh-NNGP (α≈{alpha_tanh:.3f}, depth=1)")
        overlay_ntk(2, y_tanh2_test_pred, f"tanh-NNGP (α≈{alpha_tanh:.3f}, depth=2)")
        overlay_ntk(3, y_tanh3_test_pred, f"tanh-NNGP (α≈{alpha_tanh:.3f}, depth=3)")
        plt.tight_layout()
        plt.show()

        # ---------- Fig 5–7: MLPs ----------
        def overlay_mlp(idx, n_rows, n_cols, y_pred_test, title):
            plt.subplot(n_rows, n_cols, idx)
            plt.scatter(Z_test[:, 0], Z_test[:, 1], c=y_test,
                        edgecolor="k", s=20, alpha=0.8, marker="^", cmap=cmap,
                        label="Test (true)")
            mis_idx = (y_pred_test != y_test)
            if np.any(mis_idx):
                plt.scatter(Z_test[mis_idx, 0], Z_test[mis_idx, 1],
                            facecolors="none", edgecolors="black",
                            s=60, linewidths=1.5, label="Misclassified")
            plt.title(title)
            plt.xlabel("t-SNE1 (params)")
            plt.ylabel("t-SNE2 (params)")
            plt.legend(loc="upper right", fontsize=6)

        n_cols = 3
        n_rows = int(np.ceil(len(widths) / n_cols))

        plt.figure(figsize=(4 * n_cols, 3 * n_rows))
        for j, w in enumerate(widths, start=1):
            key = ("relu", w)
            overlay_mlp(j, n_rows, n_cols, mlp_y_test_pred[key],
                        f"[{dataset_name}] MLP ReLU ({w},{w})")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(4 * n_cols, 3 * n_rows))
        for j, w in enumerate(widths, start=1):
            key = ("tanh", w)
            overlay_mlp(j, n_rows, n_cols, mlp_y_test_pred[key],
                        f"[{dataset_name}] MLP tanh ({w},{w})")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(4 * n_cols, 3 * n_rows))
        for j, w in enumerate(widths, start=1):
            key = ("logistic", w)
            overlay_mlp(j, n_rows, n_cols, mlp_y_test_pred[key],
                        f"[{dataset_name}] MLP sigmoid ({w},{w})")
        plt.tight_layout()
        plt.show()

    return results


# ============================================================
# 6. Run: baseline KCBS + 10 random rotated datasets
# ============================================================

def run_rotated_ensemble_parallel(
    n_rotations=10,
    n_samples=2000,
    noise=0.0,
    B_nc=-4.0,
    delta=0.1,
    n_avg_unitaries=10,
    seed_kernel=999,
    seed_base_rot=12345,
    n_workers=None,
    out_npz="kcbs_ensemble_avg_metrics.npz",
):
    # ------------------ kernel-averaging unitaries (built ONCE) ------------------
    rng_kernel = np.random.default_rng(seed_kernel)
    avg_measurement_sets = []
    for k in range(n_avg_unitaries):
        U_k = random_unitary_3(rng_kernel)
        Pis_k, As_k = rotate_measurements(U_k)
        avg_measurement_sets.append((Pis_k, As_k))
    print(f"Using {n_avg_unitaries} random unitaries for qutrit+chi averaged kernel.")

    # ------------------ baseline KCBS (single process, can keep plots optional) ------------------
    # X_c0, X_q0, y0, chis0, B0, d0 = generate_dataset_4d(
    #     n_samples=n_samples,
    #     noise=noise,
    #     seed=42,
    #     B_nc=B_nc,
    #     delta=delta,
    #     Pis_use=None,
    #     As_use=None,
    # )
    # if not has_two_classes(y0):
    #     raise RuntimeError(f"Baseline KCBS dataset is degenerate: only classes {np.unique(y0)}")
    # ------------------ baseline KCBS: regenerate until usable for stratify ------------------
    for ds_try in range(1, 10_000):
        X_c0, X_q0, y0, chis0, B0, d0 = generate_dataset_4d(
            n_samples=n_samples,
            noise=noise,
            seed=42 + ds_try,
            B_nc=B_nc,
            delta=delta,
            Pis_use=None,
            As_use=None,
        )
        if has_min_per_class(y0, min_count=2):
            break
    else:
        raise RuntimeError("Baseline KCBS dataset is degenerate/too-imbalanced after many retries.")


    # For big runs: disable plots in baseline too
    res0 = run_single_dataset_experiment(
        X_c0, y0, chis0, B0, d0,
        dataset_name="kcbs",
        avg_measurement_sets=avg_measurement_sets,
        make_plots=False,
        verbose=True,
    )

    # ------------------ build a fixed ordered model list from baseline result ------------------
    base_models = ["qutrit", "qutrit_chi", "rbf", "poly", "ntk1", "ntk2", "ntk3"]
    base_models = [m for m in base_models if m in res0]

    nngp_config_names = sorted(res0["nngp"].keys())
    mlp_config_names = sorted(res0["mlp"].keys())
    ordered_models = base_models + nngp_config_names + mlp_config_names

    # ------------------ online aggregators for each model/metric ------------------
    stats = {}
    for name in ordered_models:
        stats[name] = {
            "train": OnlineStats(),
            "test": OnlineStats(),
            "ctx": OnlineStats(),
            "nparams": OnlineStats(),
        }

    def _update_from_result(res):
        # base
        for m in base_models:
            stats[m]["train"].update(res[m]["train_acc"])
            stats[m]["test"].update(res[m]["test_acc"])
            stats[m]["ctx"].update(res[m]["ctx_test_acc"])
            stats[m]["nparams"].update(res[m]["n_params"])
        # nngp
        for cfg in nngp_config_names:
            d = res["nngp"][cfg]
            stats[cfg]["train"].update(d["train_acc"])
            stats[cfg]["test"].update(d["test_acc"])
            stats[cfg]["ctx"].update(d["ctx_test_acc"])
            stats[cfg]["nparams"].update(d["n_params"])
        # mlp
        for cfg in mlp_config_names:
            d = res["mlp"][cfg]
            stats[cfg]["train"].update(d["train_acc"])
            stats[cfg]["test"].update(d["test_acc"])
            stats[cfg]["ctx"].update(d["ctx_test_acc"])
            stats[cfg]["nparams"].update(d["n_params"])

    # include baseline
    _update_from_result(res0)

    # ------------------ arrays for randomness diagnostics (rotations only) ------------------
    overlaps_arr = np.zeros((n_rotations, 5), dtype=float)
    avg_overlap_arr = np.zeros(n_rotations, dtype=float)
    randomness_arr = np.zeros(n_rotations, dtype=float)

    # ------------------ parallel run for accepted rotations ------------------
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    print(f"Running {n_rotations} accepted rotations with {n_workers} workers (Windows spawn).")

    # Windows-safe spawn context
    ctx = mp.get_context("spawn")

    futures = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for job_idx in range(n_rotations):
            futures.append(
                ex.submit(
                    _run_one_accepted_rotation_job,
                    job_idx,
                    n_samples,
                    noise,
                    B_nc,
                    delta,
                    avg_measurement_sets,
                    seed_base_rot,
                )
            )

        it = as_completed(futures)
        if tqdm is not None:
            it = tqdm(it, total=n_rotations, desc="Accepted rotations")

        for k, fut in enumerate(it):
            res_r, rnd_info = fut.result()

            # update averages
            _update_from_result(res_r)

            # store randomness diagnostics
            # (map completion order to next available slot)
            overlaps_arr[k, :] = rnd_info["overlaps"]
            avg_overlap_arr[k] = rnd_info["avg_overlap"]
            randomness_arr[k] = rnd_info["randomness"]

    dt = time.time() - t0
    print(f"Done. Total wall time: {dt:.1f} s")

    # ------------------ finalize averages into arrays ------------------
    model_names = np.array(ordered_models, dtype=object)

    train_mean = np.zeros(len(ordered_models))
    train_std  = np.zeros(len(ordered_models))
    test_mean  = np.zeros(len(ordered_models))
    test_std   = np.zeros(len(ordered_models))
    ctx_mean   = np.zeros(len(ordered_models))
    ctx_std    = np.zeros(len(ordered_models))
    nparams_mean = np.zeros(len(ordered_models))

    for i, m in enumerate(ordered_models):
        train_mean[i], train_std[i] = stats[m]["train"].finalize()
        test_mean[i],  test_std[i]  = stats[m]["test"].finalize()
        ctx_mean[i],   ctx_std[i]   = stats[m]["ctx"].finalize()
        nparams_mean[i], _ = stats[m]["nparams"].finalize()

    # ------------------ print summary (like before) ------------------
    print("\n" + "=" * 70)
    print("Averaged metrics over baseline + rotations:")
    print("=" * 70)
    for i, m in enumerate(ordered_models):
        print(
            f"{m:18s} | "
            f"train = {train_mean[i]:.3f} ± {train_std[i]:.3f}, "
            f"test = {test_mean[i]:.3f} ± {test_std[i]:.3f}, "
            f"ctx_test = {ctx_mean[i]:.3f} ± {ctx_std[i]:.3f}, "
            f"n_params ≈ {nparams_mean[i]:.1f}"
        )

    # ------------------ save to NPZ ------------------
    meta = {
        "n_rotations": int(n_rotations),
        "n_total_datasets": int(n_rotations + 1),
        "n_samples": int(n_samples),
        "noise": float(noise),
        "B_nc": float(B_nc),
        "delta": float(delta),
        "n_avg_unitaries": int(n_avg_unitaries),
        "seed_kernel": int(seed_kernel),
        "seed_base_rot": int(seed_base_rot),
        "n_workers": int(n_workers),
        "wall_time_sec": float(dt),
        "created_unix": float(time.time()),
    }

    np.savez_compressed(
        out_npz,
        model_names=model_names,
        train_mean=train_mean,
        train_std=train_std,
        test_mean=test_mean,
        test_std=test_std,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
        nparams_mean=nparams_mean,
        # randomness diagnostics (rotations only)
        overlaps=overlaps_arr,
        avg_overlap=avg_overlap_arr,
        randomness=randomness_arr,
        meta_json=np.array([json.dumps(meta)], dtype=object),
    )
    print(f"\nSaved averaged metrics to: {out_npz}")

    return {
        "model_names": model_names,
        "train_mean": train_mean, "train_std": train_std,
        "test_mean": test_mean, "test_std": test_std,
        "ctx_mean": ctx_mean, "ctx_std": ctx_std,
        "nparams_mean": nparams_mean,
        "overlaps": overlaps_arr,
        "avg_overlap": avg_overlap_arr,
        "randomness": randomness_arr,
        "meta": meta,
    }


if __name__ == "__main__":
    # (Optional) avoid matplotlib GUI backend issues in subprocesses
    import matplotlib
    matplotlib.use("Agg")

    run_rotated_ensemble_parallel(
        n_rotations=10,
        n_samples=2000,
        noise=0.0,
        B_nc=-4.0,
        delta=0.1,
        n_avg_unitaries=10,
        seed_kernel=999,
        seed_base_rot=12345,
        n_workers=22,  # auto = cpu_count-1
        out_npz="kcbs_ensemble_avg_metrics_rot10.npz",
    )

