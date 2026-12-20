# KALE-Matching Theory

KALE-Matching uses the joint image–text features of iRDM to fit a regularized kernel witness. The witness compares the generated feature mean with a **reweighted reference mean**. Its coefficients also give the gradient of the optimized discrepancy with respect to the generated mean. This identity lets us fit the critic on historical features and differentiate through a small batch of fresh images.

## 1. Background

### 1.1 KALE

Let $P$ denote the generated distribution and $Q$ the reference distribution, both on the same representation space. We compare them in the direction $P\Vert Q$. For a bounded kernel $k$ with reproducing kernel Hilbert space (RKHS) $\mathcal H$ and regularization parameter $\lambda>0$, the starting point is

$$
\mathrm{KALE}_\lambda(P\Vert Q)
=(1+\lambda)\max_{f\in\mathcal H}
\left[1+\mathbb{E}_P[f]-\mathbb{E}_Q[e^f]
-\frac{\lambda}{2}\lVert f\rVert_{\mathcal H}^2\right].
$$

The value stays finite even for disjoint supports. For example, when $k(z,z)\leq 1$, the reproducing property gives $|f(z)|\leq\lVert f\rVert_{\mathcal H}$. The quadratic penalty therefore dominates the reward for large norms.

We will modify the expression **inside** the maximum by allowing a free scalar offset. We will also change the outer scaling, so we derive the temperature limits for the resulting objective directly.

### 1.2 Nyström approximation

Fix $M$ landmarks $Z$ shared by the generator and the reference set. Let $K$ be the matrix of kernel values between landmarks and $k(Z,z)$ the column of similarities to $z$. Choose a small ridge $\delta\geq 0$ so that $K+\delta I$ is positive definite. With its lower triangular Cholesky factor $C$, define

$$
CC^\top=K+\delta I,\qquad u(z)=C^{-1}k(Z,z).
$$

The resulting inner product is precisely the regularized Nyström kernel

$$
\widetilde k(z,z')=u(z)^\top u(z')
=k(Z,z)^\top(K+\delta I)^{-1}k(Z,z').
$$

With $N$ references we can store $N$ vectors of length $M$ in place of an $N\times N$ kernel matrix. A critic now has the form $h_\beta(z)=u(z)^\top\beta$. We penalize $\lVert\beta\rVert^2$ in these coordinates. The ridge $\delta$ stabilizes the landmark system, while $\lambda$ controls the distribution comparison.

## 2. KALE-Matching

### 2.1 Joint representation

A one-step generator produces an image $x=G_\theta(\epsilon,c)$ from noise $\epsilon$ and a condition $c$. We first work with a single frozen encoder.

For text conditioning, concatenate the image representation $\phi(x)$ and a scaled text embedding $\gamma\tau(c)$. A Gaussian kernel of bandwidth $\sigma>0$ on this joint vector factors into a product of image and text similarities.

$$
\begin{aligned}
z(x,c)&=[\phi(x),\,\gamma\tau(c)],\\
k(z,z')&=
\exp\!\left(-\frac{\lVert\phi(x)-\phi(x')\rVert^2}{2\sigma^2}\right)
\exp\!\left(-\frac{\gamma^2\lVert\tau(c)-\tau(c')\rVert^2}{2\sigma^2}\right).
\end{aligned}
$$

We take $P$ to be the law of $z(G_\theta(\epsilon,c),c)$ and $Q$ to assign equal mass to each reference pair in the same coordinates. Matching the joint distribution makes the discrepancy sensitive to the association between image and caption. With $\gamma=\sigma/s_{\mathrm{text}}$, changing $\sigma$ leaves the text bandwidth $s_{\mathrm{text}}>0$ fixed.

### 2.2 Regularized DV objective

Start with the expression inside the KALE maximum. Allow an **unpenalized scalar offset** $a$ in the scores and keep the penalty on $f$ alone. For fixed $f$, the expression

$$
1+\mathbb{E}_P[f]+a-e^a\mathbb{E}_Q[e^f]
$$

is strictly concave in $a$. Its derivative vanishes at $a=-\log\mathbb{E}_Q[e^f]$. Substitution gives $\mathbb{E}_P[f]-\log\mathbb{E}_Q[e^f]$, the Donsker–Varadhan (DV) variational objective. Allowing the offset changes the regularized problem because a shift by a constant can change a function's RKHS norm or take it outside $\mathcal H$.

Write $u_i$ for the Nyström vector of reference $i$ and $m=\mathbb{E}_P[u(z)]$ for the generated mean. Here $N$ is the number of reference pairs. Set $f=h_\beta/\lambda$ and multiply the penalized DV objective by $\lambda$. The coefficient penalty becomes $\lambda(\lambda/2)\lVert\beta/\lambda\rVert^2=\lVert\beta\rVert^2/2$, giving

$$
\boxed{
J_\lambda(m,\beta)
=m^\top\beta
-\lambda\log\!\left(\frac1N\sum_{i=1}^N e^{u_i^\top\beta/\lambda}\right)
-\frac12\lVert\beta\rVert^2.
}
$$

For a fixed temperature, the ideal training problem is

$$
\min_\theta V_\lambda(m_\theta),\qquad
V_\lambda(m)=\max_\beta J_\lambda(m,\beta),
$$

where $m_\theta$ is the mean under the current generator. The **maximum** selects the critic that exposes the largest penalized discrepancy. The **minimum** asks the generator to reduce that discrepancy. The quantity on the regularized DV scale is $V_\lambda/\lambda$.

### 2.3 Optimal critic

Normalizing the exponentials gives each reference a weight

$$
w_i(\beta)=\frac{e^{u_i^\top\beta/\lambda}}{\sum_j e^{u_j^\top\beta/\lambda}}.
$$

Differentiating with respect to the critic coefficients gives

$$
\nabla_\beta J_\lambda=m-\sum_i w_i(\beta)u_i-\beta,\qquad
\nabla_\beta^2J_\lambda=-I-\frac{1}{\lambda}\operatorname{Cov}_{w(\beta)}(u).
$$

The covariance is positive semidefinite, so the objective is strongly concave. The quadratic penalty dominates at infinity. Hence a unique maximizer exists, and setting the gradient to zero gives

$$
\boxed{\beta^*=m-\sum_i w_i(\beta^*)u_i.}
$$

**The optimal coefficient vector is the difference between the generated mean and a reweighted reference mean.** Each reference receives more weight when its score is high relative to the others. The weights depend on the very coefficients we seek, so fitting the critic also determines the weights.

### 2.4 Reference reweighting and temperature limits

Write $q_i=1/N$ and let $w$ range over probability vectors. Then

$$
V_\lambda(m)=\min_w\left[
\frac12\left\lVert m-\sum_i w_i u_i\right\rVert^2
+\lambda\,\mathrm{KL}(w\Vert q)\right].
$$

To verify this identity, subtract $J_\lambda(m,\beta)$ from the bracketed expression. Completing the square and using the definition of $w_i(\beta)$ gives

$$
\frac12\left\lVert m-\sum_i w_i u_i-\beta\right\rVert^2
+\lambda\,\mathrm{KL}\big(w\Vert w(\beta)\big).
$$

Both terms are nonnegative and vanish together at $\beta^*$ and $w=w(\beta^*)$. This also proves $V_\lambda(m)=0$ exactly when $m=\bar u$, the uniform reference mean. Different underlying distributions can share a finite feature mean.

For comparison, the squared maximum mean discrepancy (MMD) for $\widetilde k$ is $\lVert m-\bar u\rVert^2$. The dual form shows exactly when that quantity governs the cost.

- **Large temperature.** Comparing the minimum with the cost at $q$ forces $\mathrm{KL}(w\Vert q)\to 0$ as $\lambda\to\infty$. The witness approaches $m-\bar u$ and the value approaches $\tfrac12\lVert m-\bar u\rVert^2$, half the squared MMD for $\widetilde k$.
- **Small temperature.** Since $\mathrm{KL}(w\Vert q)\leq\log N$, the penalty vanishes uniformly as $\lambda\downarrow0$. The scaled value $V_\lambda$ approaches half the squared distance from $m$ to the convex hull of the reference vectors, the set of all their weighted means.

### 2.5 Generator gradient

At fixed $\lambda$, the unique optimum gives $\nabla_m V_\lambda(m)=\beta^*$. This follows from the envelope theorem because $\nabla_\beta J_\lambda=0$ at the optimum. Assuming differentiation under the expectation is valid,

$$
\nabla_\theta V_\lambda(m_\theta)
=\left(\frac{\partial m_\theta}{\partial\theta}\right)^\top\beta^*
=\mathbb{E}_{\epsilon,c}
\left[\nabla_\theta h_{\beta^*}\big(z(G_\theta(\epsilon,c),c)\big)\right],
$$

where the derivative on the right holds $\beta^*$ fixed. The reference term and penalty are then constant in $\theta$. For one generator update we can therefore minimize the mean witness score

$$
\mathcal L_G(\theta)=\mathbb{E}_{\epsilon,c}
\left[h_{\beta^*}\big(z(G_\theta(\epsilon,c),c)\big)\right].
$$

Gradients pass through the kernel and the frozen image encoder into the generator. The score itself can be negative even though $V_\lambda$ is nonnegative.

The KALE particle flow moves each particle along a negative witness gradient. Here a single parameter update changes many generated images, so their motions are coupled through the generator.

### 2.6 FIFO witness and fresh samples

Let $B$ recent representations $z_1,\ldots,z_B$ form a first-in, first-out (FIFO) buffer. Replace $m_\theta$ in the critic fit with $m_B=B^{-1}\sum_j u(z_j)$. Taking the inner product of the optimal coefficients with a fresh feature $u(z)$ gives

$$
h_{\beta^*}(z)
=\frac{1}{B}\sum_{j=1}^B\widetilde k(z,z_j)
-\sum_{i=1}^N w_i(\beta^*)\,u(z)^\top u_i.
$$

Minimizing this score penalizes similarity to the student history and rewards similarity to the weighted references. Both terms use the same Nyström kernel. In the large-temperature limit the reference weights become uniform, but the student term still compares fresh samples with a fixed history. In iRDM the student term uses pairwise similarities within the fresh batch, with gradients through both arguments.

Fill the buffer once and fit the first witness. Each generator update then proceeds in this order.

1. Score a fresh batch with the stored witness and differentiate only through the fresh samples.
2. Update the generator. Append the detached features from that forward pass and evict the oldest entries.
3. Calibrate the temperature and refit the witness for the next batch.

At fixed $\lambda$, the change in the optimal coefficient vector is bounded by the error in the mean.

$$
\lVert\beta^*(m_B)-\beta^*(m_\theta)\rVert
\leq \lVert m_B-m_\theta\rVert.
$$

To see this, differentiate the stationarity equation in Section 2.3 with respect to $m$. The Jacobian is $(I+\operatorname{Cov}_{w(\beta^*)}(u)/\lambda)^{-1}$, whose eigenvalues lie in $(0,1]$. Integrating along the segment between the two means gives the bound. This controls the coefficient error for exact fits at a common temperature. Older samples can still bias the mean as the generator changes.

### 2.7 Temperature control

The effective sample size (ESS) fraction of the reference weights is

$$
r=\frac{1}{N\sum_i w_i^2}=\frac{1}{1+\chi^2(w\Vert q)}.
$$

The second equality follows by expanding $\chi^2(w\Vert q)=\sum_i(w_i-q_i)^2/q_i$. Uniform weights give $r=1$. Concentration on one example gives $r=1/N$.

For fixed scores, increasing $\lambda$ makes the weights more uniform. To see why, write $t=1/\lambda$ and $A(t)=\log\sum_i e^{t s_i}$ for scores $s_i$. Then $\log r=2A(t)-A(2t)-\log N$ has derivative $2[A'(t)-A'(2t)]\leq0$ because $A''$ is a weighted score variance. This permits bisection for a reachable target. Equal scores always yield uniform weights.

The controller chooses a temperature that targets a prescribed ESS fraction on the **previous** accepted critic, using the MMD witness for the first calibration. Refitting changes the scores, so the achieved ESS fraction may differ from the target.

High ESS alone tells us little about the witness direction. At fixed $\lambda$, expanding the weighted mean to first order around $\beta=0$ gives

$$
\beta^*\approx
\left(I+\frac{\operatorname{Cov}_q(u)}{\lambda}\right)^{-1}(m-\bar u).
$$

This approximation applies when the centered scores are small compared with $\lambda$. Unequal reference variances along different directions can rotate the witness relative to MMD even when the weights are nearly uniform.

### 2.8 Multiple encoders

Each encoder $e$ has its own feature map, critic and temperature. For a batch of $R$ fresh examples, the stored critic values $J_e$ set the scale of each encoder's contribution to the combined loss.

$$
\mathcal L_G=\frac1R\sum_{j=1}^R\sum_e
\frac{h_{\beta_e}(z_{e,j})}{|J_e|+10^{-7}}.
$$

The coefficients and denominators are fixed during backpropagation. History, adaptive temperatures and changing per-encoder scales make this a sequence of local generator objectives. The fixed-temperature gradient identity above explains each update's direction under an exact current critic. It gives no convergence guarantee for the full training procedure.

## 3. Pseudocode

Algorithms 1 and 7 describe the two comparison methods. Algorithms 2–4 prepare and fit a KALE-Matching critic. Algorithms 5 and 6 show how the joint and panel trainers use it. All batch sizes refer to the full batch across workers. The pseudocode omits communication and microbatch scheduling.

### 3.1 Algorithm 1 — KALE particle flow

This is the explicit Euler update for the KALE functional in Section 1.1. The reference points stay fixed. All particles move using the same witness evaluated before any particle moves.

```text
Input: initial particles X, references Y, kernel k, λ > 0, step size η

repeat for each flow step:
    f ← maximizer over the RKHS of
        1 + mean over x in X of f(x)
          − mean over y in Y of exp(f(y))
          − (λ / 2) · ||f||²_RKHS
    for each particle x in X:
        velocity[x] ← −(1 + λ) · ∇f(x)
    X ← [x + η · velocity[x] for x in X]

return X
```

### 3.2 Algorithm 2 — Nyström reference construction

Use one representation and kernel for the joint method, or repeat this construction for each encoder in the panel. Each row of $U$ is a reference vector $u_i^\top$. Keep the landmarks and factor fixed so that generated examples use the same coordinates as the references.

```text
BuildReference(reference pairs, representation z, kernel k, M, δ):
    Y ← [z(image, caption) for each reference pair]
    Z ← select M landmarks from Y
    C ← lower Cholesky factor of k(Z, Z) + δI

    function u(y):
        return solution v of the triangular system C v = k(Z, y)

    U ← stack u(y)ᵀ as rows for y in Y
    return u, U, C
```

The joint method samples landmarks from the training set. The panel method uses k-means centroids. The kernel and representation include the feature scaling and bandwidth choices.

### 3.3 Algorithm 3 — ESS calibration

For a target fraction $\rho$, solve for the temperature in log space. Section 2.7 gives the monotonicity that determines which half of the interval to keep.

```text
Calibrate(scores, ρ):
    s ← scores − max(scores)
    d ← standard deviation of s
    if d is zero or nonfinite:
        stop calibration with an error

    lo ← log(d · 10⁻⁴)
    hi ← log(d · 10⁴)
    repeat 60 times:
        mid ← (lo + hi) / 2
        w ← softmax(s / exp(mid))
        r ← 1 / (length(w) · sum of squared weights)
        if r < ρ:
            lo ← mid
        else:
            hi ← mid
    return exp((lo + hi) / 2)
```

The result approaches an endpoint if the requested fraction lies outside the search interval. The scores come from the previous witness. Measure the achieved ESS again after fitting the new one.

### 3.4 Algorithm 4 — KALE-Matching and FIFO MMD critics

Let $H$ be a full FIFO of detached representations. The trainer maintains the sum of their Nyström features, so computing $m$ only requires dividing the sum by the capacity. In the pseudocode, $J_\lambda$ is the objective from Section 2.2. At infinite temperature its reference term is the uniform mean score.

```text
Fit(H, u, U, C, previous β, mode):
    m ← mean of u(y) over y in H
    Δ ← m − mean row of U

    if mode is FIFO MMD:
        return Δ, ||Δ||² / 2

    if mode is adaptive:
        calibration witness ← previous β if available, otherwise Δ
        λ ← Calibrate(U · calibration witness, target ESS fraction)
    else:
        λ ← fixed temperature

    start ← previous β if available, otherwise zero
    b ← minimize −Jλ(m, b) by L-BFGS starting at start
    w ← softmax(U b / λ)
    residual ← ||C (m − Uᵀw − b)||
    tolerance ← 10⁻⁹ + 10⁻³ · ||C Δ||

    if the solve failed, diagnostics are nonfinite, or residual > tolerance:
        if no previous β exists:
            stop with an initialization error
        b ← previous β

    return detach(b), Jλ(m, b)
```

The initial MMD witness calibrates the first temperature. The numerical solver starts at zero on that first fit. After a rejected refit, the retained coefficients are evaluated at the current mean and temperature so the panel has an updated normalization value.

### 3.5 Algorithm 5 — Joint KALE-Matching

The joint trainer uses a single representation $z$ that combines the image encoders with the caption. Its initial history comes from a cached pool generated by the initial student. Here and below, appending to a FIFO keeps only the newest $B$ entries.

```text
Input: student θ, reference (u, U, C), capacity B, batch size R, mode

H ← first B representations from the initial student pool
β, J ← Fit(H, u, U, C, none, mode)

repeat for each student update:
    sample R captions c and noise draws ε
    X ← Gθ(ε, c)
    Y ← z(X, c)
    loss ← mean of u(y)ᵀβ over y in Y, holding β fixed
    g ← gradient of loss with respect to θ
    θ ← AdamW step with clipped gradient g

    append detach(Y) to H
    β, J ← Fit(H, u, U, C, β, mode)

return θ
```

The joint loss uses the mean witness score directly. The fixed-temperature and FIFO MMD variants change the critic fit while retaining the same update order.

### 3.6 Algorithm 6 — Panel KALE-Matching

Each encoder has its own FIFO, feature map and critic. The student renders one shared image batch. Write $d$ for the positive gradient divisor and $R$ for the global batch size. The score normalization comes from Section 2.8.

```text
Input: student θ, panel references, capacity B, batch size R, divisor d, mode

generate B initial images with captions c₀ without tracking gradients
for each encoder e:
    Hₑ ← joint representations of the initial images and c₀ under e
    βₑ, Jₑ ← Fit(Hₑ, uₑ, Uₑ, Cₑ, none, mode)

repeat for each student update:
    sample R captions c and noise draws ε
    X ← Gθ(ε, c)
    loss ← 0
    for each encoder e:
        Yₑ ← zₑ(X, c)
        score ← mean of uₑ(y)ᵀβₑ over y in Yₑ, holding βₑ fixed
        loss ← loss + score / (|detach(Jₑ)| + 10⁻⁷)

    g ← gradient of loss / d with respect to θ
    if loss or ||g|| is nonfinite:
        skip this update and leave all histories and critics unchanged
    θ ← AdamW step with clipped gradient g

    for each encoder e:
        append detach(Yₑ) to Hₑ
        βₑ, Jₑ ← Fit(Hₑ, uₑ, Uₑ, Cₑ, βₑ, mode)

return θ
```

Each encoder's assigned worker fits its critic and broadcasts the coefficients and objective value before the next batch. Both FIFO trainers reuse the representations computed **before** the optimizer step. This avoids a second rendering pass for the history.

### 3.7 Algorithm 7 — Fresh-batch iRDM

The fresh-batch baseline replaces the FIFO witness with a differentiable comparison over all pairs in the current batch. For each encoder, $\bar u_e$ is the mean reference vector and $k_{rr,e}$ is the precomputed mean reference–reference kernel value. The latter affects normalization even though its gradient is zero.

```text
Input: student θ, panel references, batch size R, divisor d

repeat for each student update:
    sample R captions c and noise draws ε
    X ← Gθ(ε, c)
    loss ← 0
    for each encoder e:
        Y ← zₑ(X, c)
        repulsion ← mean of kₑ(Yᵢ, Yⱼ) over all R² ordered pairs
        attraction ← mean of uₑ(y)ᵀ ūₑ over y in Y
        raw ← repulsion − 2 · attraction + k_rr,e
        loss ← loss + raw / (|detach(raw)| + 10⁻⁷)

    g ← gradient of loss / d with respect to θ
    if loss and ||g|| are finite:
        θ ← AdamW step with clipped gradient g

return θ
```

The repulsion term includes the diagonal and differentiates through both arguments. Gradient caching evaluates this full-batch derivative by first computing feature gradients, then replaying each microbatch with its original captions and noise to backpropagate into the student.
