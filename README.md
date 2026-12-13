# Stochastic Learning Geometry

Double $u$ and halve $v$. The model $f(u,v)=vu$ makes exactly the same prediction, but the gradients change. So does the noise in a stochastic gradient step.

Which rescaling balances the effect of that noise against weight decay? For the example below, we can find it by minimizing a function of one variable.

[Download ZIP with PDF](https://github.com/supperidol766/stochastic-learning-geometry/archive/refs/heads/main.zip) · [PDF preview](theory/proof.pdf) · [LaTeX source](theory/proof.tex) · [Python script](verification/verify.py) · [Results](verification/results.json)

<details>
<summary><strong>Read the proof here</strong></summary>

### What has to balance?

Let $A$ be symmetric and set $T_\lambda=e^{\lambda A}$. Suppose the parameter domain is open and invariant under these maps. Assume the sample loss is differentiable and satisfies, for every sample $z$ and every real $\lambda$,

$\displaystyle \ell(T_\lambda\theta,z)=\ell(\theta,z).$

Write $\theta_\lambda=T_\lambda\theta$. We want to find the values of $\lambda$ where the drift of $C(x)=\tfrac12 x^\top A x$ vanishes. This is the equilibrium question in [Liu Ziyin et al., Theorem 4.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf#page=5).

Let $g=\nabla_\theta\ell$ and $L=\mathbb E_z\ell$. Assume the sample gradients have finite second moments and $\nabla L=\mathbb E_z g$. Write $S(\theta)$ for their covariance and $S_0=S(\theta)$.

Differentiate the symmetry identity once with respect to $\theta$ and separately with respect to $\lambda$ at zero. This gives

$\displaystyle g(\theta_\lambda,z)=T_\lambda^{-1}g(\theta,z),\qquad (A\theta)^\top g(\theta,z)=0.$

Taking means and covariances as in [Appendices B.1 and B.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf#page=17) gives

$\displaystyle S(\theta_\lambda)=T_\lambda^{-1}S_0 T_\lambda^{-1},\quad S_0 A\theta=0,\quad (A\theta)^\top\nabla L=0.$

### The drift of the quadratic observable

For $\gamma,\sigma^2\geq 0$, let $b(\theta)=-\nabla L(\theta)-2\gamma\theta$. On any interval where a solution exists, consider

$\displaystyle d\theta_t=b(\theta_t)dt+\sqrt{2\sigma^2 S(\theta_t)} dW_t.$

Freeze the coefficients at $\theta$. One Euler–Maruyama step is $\theta^+=\theta+hb+\sqrt h \xi$, where $\xi$ is Gaussian with mean zero and covariance $2\sigma^2 S_0$.

Interpolate linearly between $\theta$ and $\theta^+$ for $0\leq s\leq 1$. The mean is $m_s=\theta+shb$. The cross term drops out when we average the quadratic expansion.

$\displaystyle \mathbb E C(m_s+s\sqrt h \xi)-C(m_s) =s^2h\sigma^2\mathrm{Tr}(AS_0).$

The laws along this interpolation form a constant-speed Wasserstein geodesic. Indeed, set $Z=hb+\sqrt h \xi$ and let $\mu_s$ be the law of $\theta+sZ$. Coupling two points with the same $Z$ gives the upper bound below. The reverse triangle inequality through the point mass at $\theta$ gives the matching lower bound.

$\displaystyle W_2(\mu_s,\mu_t)=|s-t|(\mathbb E\lVert Z\rVert^2)^{1/2}.$

At $s=1$, adding $C(m_1)-C(\theta)$ and dividing by $h$ gives

$\displaystyle \frac{\mathbb E C(\theta^+)-C(\theta)}{h} =\theta^\top A b+\frac h2 b^\top A b+\sigma^2\mathrm{Tr}(AS_0).$

The loss gradient contributes zero to $\theta^\top A b$, leaving $-4\gamma C(\theta)$. Letting $h$ tend to zero at fixed $\sigma^2$ gives the Itô drift

$\displaystyle G(\theta)=-4\gamma C(\theta)+\sigma^2\mathrm{Tr}(AS_0).$

Since $S_0 A\theta=0$, the stochastic term in Itô's formula vanishes too. Thus $dC(\theta_t)=G(\theta_t)dt$.

### A convex function of the scale

Set $M_\lambda=T_\lambda^\top T_\lambda=e^{2\lambda A}$. This curve is a geodesic for the [affine-invariant metric on positive definite matrices](https://doi.org/10.1007/s11263-005-3222-z). The covariance identity gives $\mathrm{Tr}(S(\theta_\lambda))=\mathrm{Tr}(M_\lambda^{-1}S_0)$. Define

$\displaystyle V_\theta(\lambda)=\gamma\lVert\theta_\lambda\rVert^2+ \frac{\sigma^2}{2}\mathrm{Tr}(M_\lambda^{-1}S_0).$

Both terms are nonnegative. Since $A$ commutes with $T_\lambda$, we get

$\displaystyle V_\theta'(\lambda)=2\gamma\theta_\lambda^\top A\theta_\lambda -\sigma^2\mathrm{Tr}(A S(\theta_\lambda))=-G(\theta_\lambda).$

Differentiating again gives

$\displaystyle V_\theta''(\lambda)=4\gamma\lVert A\theta_\lambda\rVert^2 +2\sigma^2\lVert A T_\lambda^{-1}S_0^{1/2}\rVert_F^2\geq 0.$

[Liu Ziyin, Xu, and Chuang, Appendix B.3](https://papers.neurips.cc/paper_files/paper/2025/file/51173cf34c5faac9796a47dc2fdd3a71-Paper-Conference.pdf#page=21) give a related argument for the uncentered second moment of minibatch gradients. Here $S_0$ is the centered covariance.

### Existence and uniqueness

The derivative of $C(\theta_\lambda)$ is $\lVert A\theta_\lambda\rVert^2\geq 0$. The derivative of $G(\theta_\lambda)$ is $-V_\theta''(\lambda)\leq 0$.

Each term in the curvature formula is either zero everywhere or positive everywhere. This follows because $T_\lambda$ is invertible and commutes with $A$.

If $V_\theta''(0)=0$, the potential is affine and nonnegative on the whole real line. It must be constant. Every scale is then an equilibrium.

Otherwise $V_\theta'$ is strictly increasing. If it has a zero, that zero is unique. If it has none, it has a constant sign. Suppose first that $V_\theta'>0$. Its limit $c$ at $-\infty$ is nonnegative. For $\lambda<0$,

$\displaystyle 0\leq V_\theta(\lambda)=V_\theta(0)-\int_\lambda^0 V_\theta'(s) ds \leq V_\theta(0)+c\lambda.$

A positive $c$ would make the last expression negative for sufficiently negative $\lambda$. Hence $c=0$. If $V_\theta'<0$, the same argument applied to $V_\theta(-\lambda)$ gives a zero limit at $+\infty$. Strict monotonicity rules out a second zero, even as a limit.

### Differentiability at a finite root

Put $F(\theta,\lambda)=V_\theta'(\lambda)$. Suppose $F(\theta_0,\lambda_0)=0$, $c=\partial_\lambda F(\theta_0,\lambda_0)>0$, and $S$ is differentiable at $\theta_0$.

The squared Frobenius norm in the curvature formula equals $\mathrm{Tr}(A^2 T_\lambda^{-2} S(\theta))$. Thus $\partial_\lambda F$ is continuous at the root and stays above $c/2$ nearby. No derivative of the matrix square root is needed.

Choose a small interval around $\lambda_0$. At its endpoints $F$ has opposite signs, and these signs persist for $\theta$ close to $\theta_0$. There is a unique root $\lambda^*(\theta)$ in the interval.

Set $\delta=\lambda^*(\theta_0+u)-\lambda_0$. The mean value theorem gives an intermediate point $\tilde\lambda$ such that

$\displaystyle 0=F(\theta_0+u,\lambda_0)+ \partial_\lambda F(\theta_0+u,\tilde\lambda)\delta.$

The first term is $D_\theta F(\theta_0,\lambda_0)[u]+o(\lVert u\rVert)$. The lower bound on the second term's coefficient gives $\delta=O(\lVert u\rVert)$, so $\tilde\lambda$ tends to $\lambda_0$. It follows that

$\displaystyle D\lambda^*(\theta_0)[u]= -\frac{D_\theta F(\theta_0,\lambda_0)[u]}{V_{\theta_0}''(\lambda_0)}.$

The selected point $T_{\lambda^*(\theta)}\theta$ is differentiable as well. If $S$ is continuously differentiable nearby, the implicit function theorem gives the same regularity for the selection.

### Normalization

[Equation (6) of the 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf#page=4) defines $C_{\mathrm{p}}=2C$. Its drift under the diffusion above is

$\displaystyle -4\gamma C_{\mathrm{p}}+2\sigma^2\mathrm{Tr}(AS_0).$

The paper's Eq. (7) uses $\sigma^2$ as the trace coefficient. To recover that formula, replace $\gamma$ by $2\gamma$ in the potential. The two conventions can give different equilibrium coordinates for the same parameter values.

The orbit describes how the loss stays fixed as we rescale the parameters. A zero of the drift on this orbit gives no convergence guarantee for SGD.

</details>

## The argument

[Liu Ziyin et al. (NeurIPS 2024, Theorem 4.3)](https://proceedings.neurips.cc/paper_files/paper/2024/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf#page=5) study this balance for a class of symmetries. Their proof groups terms by the signs of eigenvalues. This note uses convexity.

Suppose the transformation $\theta_\lambda=e^{\lambda A}\theta$ leaves every sample loss unchanged, with $A$ symmetric. Let $S$ be the covariance of the sample gradients.

Here $\gamma$ controls weight decay and $\sigma^2$ sets the noise level. Consider the potential

$$
V(\lambda)=\gamma\lVert\theta_\lambda\rVert^2+
\frac{\sigma^2}{2}\mathrm{Tr}(S(\theta_\lambda)).
$$

In the diffusion model, the drift of $C(\theta)=\tfrac12\theta^\top A\theta$ at $\theta_\lambda$ is $-V'(\lambda)$. A finite equilibrium therefore minimizes $V$. The proof also covers cases where the drift approaches zero only at infinity.

The original paper defines its observable as $2C$. Section 5 of the note explains how this changes the noise term.

[Liu Ziyin, Xu, and Chuang (NeurIPS 2025, Appendix B.3)](https://papers.neurips.cc/paper_files/paper/2025/file/51173cf34c5faac9796a47dc2fdd3a71-Paper-Conference.pdf#page=21) use a similar convexity argument. Their potential uses the uncentered second moment of minibatch gradients.

## A numerical example

Start with $u=(2,1)$ and $v=0.5$. Multiply $u$ by $e^\lambda$ and divide $v$ by the same factor. For this rescaling, $C$ is half the difference between the squared norms of the two factors.

The loss is $\tfrac12\lVert vu-y\rVert^2$. The Gaussian target $y$ has mean $(0.8,0.7)$ and covariance $\mathrm{diag}(1,9)$.

With $\gamma=0.04$ and $\sigma^2=0.08$, the potential and its minimizer are

$$
V(\lambda)=0.72e^{2\lambda}+0.11e^{-2\lambda},
\qquad \lambda^*=\frac14\log\frac{0.11}{0.72}.
$$

At each scale, the script averages the change in $C$ over one Euler–Maruyama step and divides by $h$. It then subtracts $h b^\top A b/2$ to estimate the diffusion drift. Here $b$ is the drift of the parameters. This test does not measure convergence of SGD.

| Equilibrium coordinate | Value |
|---|---:|
| Theoretical value | -0.46969271 |
| Monte Carlo estimate | -0.46959252 |
| Absolute error | 0.00010019 |
| Estimated standard error | 0.00084540 |

All seven checks passed. The run used $h=0.02$ and seed `20261213`. Each grid point used the same 60,000 antithetic pairs, so the errors across the grid are correlated.

For the case without weight decay, see [Liu Ziyin, Li, and Ueda, Theorem 1](https://arxiv.org/pdf/2308.06671#page=2). [Kangqiao Liu, Section 4 (preprint)](https://arxiv.org/pdf/2612.06810#page=4) discusses the finite-step term in discrete SGD.

## Reproduce the example

From the repository root, create a virtual environment on macOS or Linux.

```bash
python3 -m venv ../slg-venv
source ../slg-venv/bin/activate
python -m pip install -r verification/requirements.txt
python verification/verify.py --mode formal --out verification/runs/formal
```

Use a fresh output directory for each run. The script writes `results.json` and exits with a nonzero status if a check fails. For a quick run, use `--mode smoke` with 2,000 pairs.

Both modes passed on CPU with Python 3.12.16 and NumPy 2.3.5, and with Python 3.14.0 and NumPy 2.5.5. Finite differences can vary slightly across platforms.

To rebuild the PDF, run `pdflatex proof.tex` twice in `theory/` with TeX Live and `newtx` installed.

## Disclosure

AI assistance was used to write the verification code and check the derivation for logical errors.
