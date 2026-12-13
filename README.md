# Stochastic Learning Geometry

Double $u$ and halve $v$. The model $f(u,v)=vu$ makes exactly the same prediction, but the gradients change. So does the noise in a stochastic gradient step.

Which rescaling balances the effect of that noise against weight decay? For the example below, we can find it by minimizing a function of one variable.

[Read the two-page proof](theory/proof.pdf) · [LaTeX source](theory/proof.tex) · [Python script](verification/verify.py) · [Results](verification/results.json)

## The argument

[Liu Ziyin et al. (NeurIPS 2024, Theorem 4.3)](https://proceedings.neurips.cc/paper_files/paper/2024/file/aa933b5abc1be30baece1d230ec575a7-Paper-Conference.pdf#page=5) study this balance for a class of symmetries. Their proof groups terms by the signs of eigenvalues. This note uses convexity.

Suppose the transformation $\theta_\lambda=e^{\lambda A}\theta$ leaves every sample loss unchanged, with $A$ symmetric. Let $S$ be the covariance of the sample gradients.

Here $\gamma$ controls weight decay and $\sigma^2$ sets the noise level. Consider the potential

$$
V(\lambda)=\gamma\lVert\theta_\lambda\rVert^2+
\frac{\sigma^2}{2}\operatorname{Tr} S(\theta_\lambda).
$$

In the diffusion model, the drift of $C(\theta)=\tfrac12\theta^\top A\theta$ at $\theta_\lambda$ is $-V'(\lambda)$. A finite equilibrium therefore minimizes $V$. The proof also covers cases where the drift approaches zero only at infinity.

The original paper defines its observable as $2C$. Section 5 of the note explains how this changes the noise term.

[Liu Ziyin, Xu, and Chuang (NeurIPS 2025, Appendix B.3)](https://papers.neurips.cc/paper_files/paper/2025/file/51173cf34c5faac9796a47dc2fdd3a71-Paper-Conference.pdf#page=21) use a similar convexity argument. Their potential uses the uncentered second moment of minibatch gradients.

## A numerical example

Start with $u=(2,1)$ and $v=0.5$. Multiply $u$ by $e^\lambda$ and divide $v$ by the same factor. For this rescaling, $C$ is half the difference between the squared norms of the two factors.

The loss is $\tfrac12\lVert vu-y\rVert^2$. The Gaussian target $y$ has mean $(0.8,0.7)$ and covariance $\operatorname{diag}(1,9)$.

With $\gamma=0.04$ and $\sigma^2=0.08$, the potential and its minimizer are

$$
V(\lambda)=0.72e^{2\lambda}+0.11e^{-2\lambda},
\qquad \lambda^*=\frac14\log\frac{0.11}{0.72}.
$$

At each scale, the script estimates the drift by averaging one-step Euler–Maruyama updates. It subtracts the finite-step term $h b^\top A b/2$, where $b$ is the drift of the parameters. This checks the one-step formula. It leaves the question of SGD convergence open.

| Equilibrium coordinate | Value |
|---|---:|
| Theoretical value | -0.46969271 |
| Monte Carlo estimate | -0.46959252 |
| Absolute error | 0.00010019 |
| Estimated standard error | 0.00084540 |

All seven checks passed. The run used $h=0.02$ and seed `20261213`. Each grid point used the same 60,000 antithetic pairs, so the errors across the grid are correlated.

For the case without weight decay, see [Liu Ziyin, Li, and Ueda, Theorem 1](https://arxiv.org/pdf/2308.06671#page=2). [Kangqiao Liu, Section 4 (preprint)](https://arxiv.org/pdf/2612.06810#page=4) discusses the finite-step term in discrete SGD.

## Reproduce the example

Run these commands from the repository root.

```bash
python -m pip install -r verification/requirements.txt
python verification/verify.py --mode formal --out verification/runs/formal
```

Use a fresh output directory for each run. The script writes `results.json` and exits with a nonzero status if a check fails. For a quick run, use `--mode smoke` with 2,000 pairs.

Both modes passed with Python 3.12.16 and NumPy 2.3.5 on CPU. Finite differences can vary slightly across platforms.

To rebuild the PDF, run `pdflatex proof.tex` twice in `theory/` with TeX Live and `newtx` installed.

## Disclosure

AI assistance was used to write the verification code and check the derivation for logical errors.
