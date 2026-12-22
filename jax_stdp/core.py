"""Jittable Map-STDP flow-engine primitives (mapstdp/core.py and the v4 path of models/helpers/agent.py).

Arrays follow the NumPy code: W[i, j] is the synapse from presynaptic j to postsynaptic i, T = W / d with d_j the
column sum, module tables are [post module, pre module]. Module labels enter as one-hot matrices H (N x K), so every
function is shape-static and works under jit / vmap. Each function names the NumPy function it reproduces."""
import jax.numpy as jnp

ALPHA, N_HOPS = 0.2, 20  # models.basic ALPHA, N_HOPS
ETA_V, TAU_E, EPS_H, WMIN = 0.1, 3.0, 5.0, 1e-3  # agent ETA_V, TAU_E, EPS_H, WMIN
ETA_TAU, TD_TAU, BETA_TAU_F, BETA_TAU_S = 300.0, 1000.0, 20.0, 100.0  # agent ETA_TAU, TD_TAU, BETA_TAU_F / _S
MSTAR_CLIP = 20.0


def transition(W):
    return W / W.sum(0)


def flow(W, v, alpha=ALPHA, n=N_HOPS):
    """core.flow with n hops: pi_0 = v, pi_{k+1} = (1 - alpha) T pi_k + alpha v."""
    T = transition(W)
    pi = v
    for _ in range(n):
        pi = (1 - alpha) * T @ pi + alpha * v
    return pi


def module_stats(W, pi, H):
    """core.module_stats: p (visit), q (exit), JK (module flow) from the one-hot module matrix H (N x K)."""
    J = transition(W) * pi
    JK = H.T @ J @ H
    p = H.T @ pi
    q = JK.sum(0) - jnp.diag(JK)
    return p, q, JK


def mstar(p, q, clip=MSTAR_CLIP):
    """core.mstar: log2(q_tot (p + q) / q^2) clipped to [0, clip], nan and +inf -> clip."""
    M = jnp.log2(q.sum() * (p + q) / q ** 2)
    M = jnp.where(jnp.isnan(M) | jnp.isposinf(M), clip, M)
    return jnp.clip(M, 0.0, clip)


def modulator(p, q, route):
    """core.modulator(routing='exempt'): g[b, a] = M*_a (b != a), 0 on routing pairs (route: K x K bool)."""
    K = p.shape[0]
    g = mstar(p, q)[None, :] * (1.0 - jnp.eye(K))
    return jnp.where(route, 0.0, g)


def centered(tab, W, H):
    """core.centered: tab[m(i), m(j)] - sum_k T[k, j] tab[m(k), m(j)]."""
    G = H @ tab @ H.T
    return G - (transition(W) * G).sum(0)


def clip_weights(W, mask, wmin=WMIN, wmax=1.0):
    """core.clip_weights."""
    return jnp.where(mask, jnp.clip(W, wmin, wmax), 0.0)


def policy(p_r, isA, beta):
    """core.policy on the readout partition: p_a^beta / sum over the action groups (isA: Kr bool); returns the
    probabilities over the action groups in readout order (A groups are the last n entries, as in the NumPy code)."""
    pa = jnp.where(isA, p_r, 1.0) ** beta
    pa = jnp.where(isA, pa, 0.0)
    return pa / pa.sum()


def eligibility_step(e, W, kappa, pi, Hr, isA, a_mod, beta, tau_e=TAU_E):
    """core.eligibility_step with action_score: h_b = beta (1[b = a] - P_beta(b)) / J^in_b on action modules of the
    readout partition (Hr: N x Kr one-hot), e <- (1 - 1/tau_e) e + kappa_ij (h_{mr(i)} - sum_k T_kj h_{mr(k)})."""
    Jin = Hr.T @ (transition(W) * pi).sum(1)
    Ja = jnp.where(isA, Jin, 1.0)
    P = jnp.where(isA, Ja ** beta, 0.0)
    P = P / P.sum()
    h = jnp.where(isA, -beta * P / Ja, 0.0)
    h = h + jnp.where(jnp.arange(h.shape[0]) == a_mod, beta / Ja, 0.0)
    hi = Hr @ h  # h_{mr(i)}
    base = (transition(W) * hi[:, None]).sum(0)  # sum_k T_kj h_{mr(k)}
    return (1 - 1 / tau_e) * e + kappa * (hi[:, None] - base[None, :])


def structural_update(W, mask, g, kappa, H, lam, wmin=WMIN):
    """core.structural_update (eps = 0): W - lam (g_ij - gbar_j) kappa_ij, clipped."""
    return clip_weights(W - lam * centered(g, W, H) * kappa, mask, wmin)


def homeostasis_update(W, mask, kappa, eps_h=EPS_H, wmin=WMIN):
    """core.homeostasis_update: W - eps_h (d_j - 1) kappa_ij, clipped."""
    return clip_weights(W - eps_h * (W.sum(0) - 1) * kappa, mask, wmin)
