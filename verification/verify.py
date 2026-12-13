import argparse
import json
from pathlib import Path

import numpy as np


SEED = 20261213
H, GAMMA, SIGMA2 = 0.02, 0.04, 0.08
A = np.array([1., 1., -1.])
REF = np.array([2., 1., 0.5])
Y_MEAN = np.array([0.8, 0.7])
OMEGA = np.diag([1., 9.])


def charge(x):
    return 0.5 * np.sum(A * x*x, axis=-1)


def state(lam):
    theta = np.exp(lam*A) * REF
    u, v = theta[:2], theta[2]
    J = np.vstack([v*np.eye(2), u])
    grad = J @ (v*u - Y_MEAN)
    S = J @ OMEGA @ J.T
    b = -grad - 2*GAMMA*theta
    G = -4*GAMMA*charge(theta) + SIGMA2*np.sum(A*np.diag(S))
    V = GAMMA*(theta @ theta) + SIGMA2/2*np.trace(S)
    Vpp = 4*GAMMA*((A*theta) @ (A*theta)) + 2*SIGMA2*np.trace(S)
    return theta, J, S, b, float(G), float(V), float(Vpp)


def response(lam, eps, s=1., h=H):
    theta, J, S, b, *_ = state(lam)
    xi = np.sqrt(2*SIGMA2) * (eps @ J.T)
    m = theta + s*h*b
    dx = s*np.sqrt(h)*xi
    d = 0.5*(charge(m + dx) + charge(m - dx)) - charge(m)
    theory = s*s*h*SIGMA2*np.sum(A*np.diag(S))
    return float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(eps))), float(theory)


def drift(lam, eps, h=H):
    theta, _, _, b, G, _, _ = state(lam)
    d, se, _ = response(lam, eps, h=h)
    raw = (float(charge(theta + h*b) - charge(theta)) + d)/h
    return raw - h/2*np.sum(A*b*b), se/h, raw, G


def bisect(fun, lo=-1.5, hi=0.5):
    if not fun(lo) > 0 > fun(hi):
        raise ValueError('Root is not bracketed')
    for _ in range(45):
        mid = (lo + hi)/2
        if fun(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def verify(mode):
    n = 60000 if mode == 'formal' else 2000
    rng = np.random.default_rng(SEED)
    eps = rng.standard_normal((n, 2)) @ np.diag([1., 3.])
    ss = np.linspace(0, 1, 9)
    fusion = np.array([response(0., eps, s) for s in ss])
    ls = np.linspace(-1.15, 0.15, 53)
    rows = np.array([drift(lam, eps) for lam in ls])
    exact = rows[:, 3]
    delta = 1e-5
    vp = np.array([(state(lam + delta)[5] - state(lam - delta)[5])/(2*delta) for lam in ls])
    vpp = np.array([(state(lam + delta)[5] - 2*state(lam)[5] + state(lam - delta)[5])/delta**2 for lam in ls])
    u, v = REF[:2], REF[2]
    plus = 2*GAMMA*(u @ u) + SIGMA2*(u @ OMEGA @ u)
    minus = 2*GAMMA*v*v + SIGMA2*v*v*np.trace(OMEGA)
    root = float(.25*np.log(minus/plus))
    root_mc = bisect(lambda lam: drift(lam, eps)[0])
    root_se = float(drift(root_mc, eps)[1]/state(root_mc)[6])
    root_z = abs(root_mc - root)/root_se
    fusion_z = float(np.max(np.abs(fusion[1:, 0] - fusion[1:, 2])/fusion[1:, 1]))
    residual = float(np.max(np.abs(exact + vp)))
    curvature = float(np.min(vpp))
    left, right = state(root - .25)[4], state(root + .25)[4]
    S0 = state(0.)[2]
    transport, orthogonality = 0., 0.
    for lam in ls:
        theta, J, S, *_ = state(lam)
        inv = np.exp(-lam*A)
        transport = max(transport, float(np.max(np.abs(S - inv[:, None]*S0*inv[None, :]))))
        orthogonality = max(orthogonality, float(np.max(np.abs(J.T @ (A*theta)))))
    b0 = state(0.)[3]
    finite = []
    for h in [.04, .02, .01, .005]:
        corrected, _, raw, theory = drift(0., eps, h)
        finite.append(dict(h=h, raw_drift=raw, expected_finite_step_bias=float(h/2*np.sum(A*b0*b0)), corrected_drift=corrected, theory=theory))
    checks = dict(
        fusion_within_5_mc_se=fusion_z < 5,
        drift_equals_negative_potential_derivative=residual < 1e-7,
        positive_curvature_on_grid=curvature > 0,
        root_within_5_mc_se=root_z < 5,
        drift_signs_at_root_offsets=left > 0 > right,
        covariance_transport=transport < 1e-10,
        sample_gradient_orthogonality=orthogonality < 1e-10,
    )
    return dict(
        protocol='SGE_Noise_Equilibrium_v1', mode=mode,
        status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
        max_fusion_z=fusion_z, root_z=root_z, max_transport_error=transport,
        max_orthogonality_error=orthogonality, seed=SEED,
        independent_antithetic_pairs=n, euler_h=H, gamma=GAMMA, sigma2=SIGMA2,
        fusion=[dict(s=float(s), mc=float(r[0]), se=float(r[1]), theory=float(r[2])) for s, r in zip(ss, fusion)],
        max_abs_G_plus_numeric_Vprime=residual, min_numeric_Vpp=curvature,
        max_abs_Vpp_error=float(np.max(np.abs(vpp - np.array([state(lam)[6] for lam in ls])))),
        max_abs_mc_drift_error=float(np.max(np.abs(rows[:, 0] - exact))),
        root_theory=root, root_mc=root_mc, root_mc_se_approx=root_se,
        root_abs_error=abs(root_mc - root), drift_left=left, drift_right=right,
        finite_step=finite,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'formal'], default='formal')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'results.json'
    if path.exists():
        raise SystemExit(f'{path} already exists')
    result = verify(args.mode)
    text = json.dumps(result, indent=2)
    path.write_text(text + '\n')
    print(text)
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
