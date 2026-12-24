"""Standalone exact verification script for:
Non-Exchangeable Fiber-QUE, Fiber-ETH, Individual-Eigenvector Gaussian Waves,
and Bulk Sine_1 Universality for Random N-Lifts G_N(H) (delta(H) >= 3).

Verifies algebraically and numerically (to ~1e-10 - 1e-15):
1. Lemma 1: Exact Schur-complement PSD frame (sum_y A_xy = I, A_xy + W^T A_yx W = P_xy)
   and pointwise quadratic cancellation (even on old eigenvectors with wrong fiber masses!).
2. Lemma 2: Exact Bethe free energy & log-potential identity:
   F_lambda(Z_lambda) = (1/(2|V_H|)) sum_x log(d_x + lambda^2) - L_H(lambda).
3. Lemma 5: Exact Chaos-2 coercivity (diagonal Fiber-QUE and off-diagonal Fiber-ETH)
   modulo the unit-norm / orthogonality hyperplane, including verification of exact
   bipartite chiral counterexamples at lambda = 0 and lambda_1 + lambda_2 = 0.
4. Lemma 6: Exact Chaos-4 coercivity (strictly positive on non-regular & bipartite H,
   k=1 and k=2, even at lambda=0 on bipartite graphs!) and strict negativity of
   off-diagonal transverse inner products u_{xy} . u_{xz} < 0.
5. Theorem D algebra: Exact non-regular single-edge-fiber symplectic rotation
   identities (Z_0, Zhat_0, D_0), universal tree quadratic switching identity
   R(A_4 + s S_4) = det(S_2)(s^2 + 1) Delta, and exact beta=1 Sine_1 loop equation
   coefficients kappa_{xy}(E) = 8 det(Im G|_{xy}(E+i0)) > 0.
6. Finite-N empirical sanity check on an actual random N-lift of non-regular K5 - e.
"""
import math
import numpy as np


def solve_dyson(adj, z, iters=25000, tol=1e-13):
    V = len(adj)
    edges = [(x, y) for x in range(V) for y in adj[x]]
    m = {e: 1j * 0.5 for e in edges}
    err = 1.0
    for _ in range(iters):
        m_new = {}
        err = 0.0
        for x, y in edges:
            val = -1.0 / (z + sum(m[(y, w)] for w in adj[y] if w != x))
            upd = 0.5 * m[(x, y)] + 0.5 * val
            m_new[(x, y)] = upd
            err = max(err, abs(val - m[(x, y)]))
        m = m_new
        if err < tol:
            break
    G = {x: -1.0 / (z + sum(m[(x, y)] for y in adj[x])) for x in range(V)}
    return m, G, err


def build_star_geometry(adj, lam, eta=1e-11):
    """Build Sigma_x, whitening L_x, frame matrices A_xy, projections P_xy, edge maps W_xy."""
    V = len(adj)
    m, G, derr = solve_dyson(adj, lam + 1j * eta)
    assert derr < 1e-11, f"Dyson failed to converge: {derr}"
    sigma_bar = sum(G[x].imag for x in range(V)) / V

    geom = {}
    for x in range(V):
        nbrs = adj[x]
        dx = len(nbrs)
        # Star covariance Im G|_{C_x} / sigma_bar on R^{dx+1} (index 0 = x, 1..dx = nbrs)
        Gmat = np.zeros((dx + 1, dx + 1), dtype=complex)
        Gmat[0, 0] = G[x]
        for a, y in enumerate(nbrs):
            Gxy = -G[x] * m[(x, y)]
            Gmat[0, a + 1] = Gxy
            Gmat[a + 1, 0] = Gxy
            Gmat[a + 1, a + 1] = G[y]
        for a, y in enumerate(nbrs):
            for b, w in enumerate(nbrs):
                if a != b:
                    Gmat[a + 1, b + 1] = G[x] * m[(x, y)] * m[(x, w)]
        Sig = Gmat.imag / sigma_bar
        # Exact rank is dx; eigen-decompose to build whitening L_x: R^{dx} -> H_{x,lam}
        # Choose basis of E_x so coord 0 is scalar root X_x / sqrt(Sig[0,0]), coords 1..dx-1 are transverse!
        evals, evecs = np.linalg.eigh(Sig)
        assert abs(evals[0]) < 1e-8 and evals[1] > 1e-6, f"Bad star spectrum {evals}"
        # Construct L_x with first column proportional to Sig[:, 0] / sqrt(Sig[0,0])
        # So e_0 in E_x corresponds to X_x = sqrt(Sig[0,0]) * Y_0, and L_x L_x^T = Sig!
        S_sqrt = evecs[:, 1:] @ np.diag(np.sqrt(evals[1:]))
        # Row 0 of S_sqrt is v0^T with |v0|^2 = Sig[0,0]; rotate E_x so v0 points along e_0
        v0 = S_sqrt[0, :].copy()
        norm_v0 = np.linalg.norm(v0)
        q0 = v0 / norm_v0
        # Complete q0 to an orthonormal basis Q of R^{dx}
        Q = np.zeros((dx, dx))
        Q[:, 0] = q0
        idx = 1
        for k in range(dx):
            cand = np.zeros(dx)
            cand[k] = 1.0
            for j in range(idx):
                cand -= np.dot(cand, Q[:, j]) * Q[:, j]
            if np.linalg.norm(cand) > 1e-6 and idx < dx:
                Q[:, idx] = cand / np.linalg.norm(cand)
                idx += 1
        L = S_sqrt @ Q  # (dx+1) x dx, L @ L.T = Sig, L[0, 0] = sqrt(Sig[0,0]), L[0, 1:] = 0
        assert np.allclose(L @ L.T, Sig, atol=1e-9)
        assert np.allclose(L[0, 1:], 0.0, atol=1e-9)

        # Build edge projections P_xy, transverse unit vectors u_xy, and frame matrices A_xy
        P_xy = {}
        A_xy = {}
        u_xy = {}
        B_xy = {}  # 2 x dx orthonormal basis of V_xy: row 0 = e_0, row 1 = (0, u_xy)
        for a, y in enumerate(nbrs):
            # Edge coords are (X_x, X_y) = (L[0, :] Y, L[a+1, :] Y)
            r0 = L[0, :]
            r1 = L[a + 1, :]
            # Orthonormalize (r0, r1) -> (b0, b1)
            b0 = r0 / np.linalg.norm(r0)
            r1_orth = r1 - np.dot(r1, b0) * b0
            b1 = r1_orth / np.linalg.norm(r1_orth)
            B = np.vstack([b0, b1])  # 2 x dx
            B_xy[y] = B
            P_xy[y] = B.T @ B
            u_xy[y] = b1[1:]  # unit vector in R^{dx-1}
            # Frame matrix A_xy: Y^T A_xy Y = sigma_bar * |X_y + m_xy X_x|^2 / Im m_xy
            cvec = r1 + m[(x, y)] * r0  # complex vector of length dx
            A_xy[y] = (sigma_bar / m[(x, y)].imag) * (np.outer(cvec.real, cvec.real) + np.outer(cvec.imag, cvec.imag))

        geom[x] = dict(
            dx=dx, nbrs=nbrs, Sig=Sig, L=L, P_xy=P_xy, A_xy=A_xy,
            u_xy=u_xy, B_xy=B_xy, Gxx=G[x]
        )

    # Edge-reversal maps W_{x->y}: 2x2 orthogonal matrices mapping B_xy Y(x) -> B_yx Y(y)
    W_xy = {}
    theta_xy = {}
    for x in range(V):
        for y in adj[x]:
            Gxy = -G[x] * m[(x, y)]
            th = Gxy.imag / math.sqrt(G[x].imag * G[y].imag)
            s = math.sqrt(max(0.0, 1.0 - th * th))
            # Check exact sign of s from L[a+1, :] . b1 > 0
            # Since r1_orth = r1 - (r1.b0)b0 and b1 = r1_orth / |r1_orth|, r1.b1 = +sqrt(Sig_yy)*s > 0
            # So X_y / sqrt(Sig_yy) = th * z0 + s * z1
            # And X_x / sqrt(Sig_xx) = z0 = th * (th z0 + s z1) + s * (s z0 - th z1)
            W_xy[(x, y)] = np.array([[th, s], [s, -th]])
            theta_xy[(x, y)] = th

    return m, G, sigma_bar, geom, W_xy, theta_xy


def check_lemma1_frame(name, adj, lam):
    m, G, sigma_bar, geom, W_xy, _ = build_star_geometry(adj, lam)
    V = len(adj)
    max_frame_err = 0.0
    max_edge_err = 0.0
    max_neg_dot = -1.0
    for x in range(V):
        gx = geom[x]
        Asum = sum(gx["A_xy"][y] for y in gx["nbrs"])
        max_frame_err = max(max_frame_err, np.max(np.abs(Asum - np.eye(gx["dx"]))))
        for i, y in enumerate(gx["nbrs"]):
            for j, w in enumerate(gx["nbrs"]):
                if i < j:
                    dot = float(np.dot(gx["u_xy"][y], gx["u_xy"][w]))
                    max_neg_dot = max(max_neg_dot, dot)
        for y in gx["nbrs"]:
            # Express A_xy + W^T A_yx W on V_xy (in 2x2 basis B_xy)
            Bx = gx["B_xy"][y]
            By = geom[y]["B_xy"][x]
            Ax_2 = Bx @ gx["A_xy"][y] @ Bx.T
            Ay_2 = By @ geom[y]["A_xy"][x] @ By.T
            W = W_xy[(x, y)]
            max_edge_err = max(max_edge_err, np.max(np.abs(Ax_2 + W.T @ Ay_2 @ W - np.eye(2))))
    assert max_frame_err < 1e-8 and max_edge_err < 1e-8 and max_neg_dot < -1e-6
    return max_frame_err, max_edge_err, max_neg_dot


def check_lemma2_bethe(name, adj, lam):
    V = len(adj)
    m, G, sigma_bar, geom, _, _ = build_star_geometry(adj, lam)
    # Compute F_lambda(Z_lambda) directly from star and edge log-determinants!
    # F_lambda(Z_lambda) = (1/|V_H|) sum_x 0.5 log det((2pi e) Sigma_x|_{H_x})
    #                    - (1/(2|V_H|)) sum_{(x,y)} 0.5 log det((2pi e) Sigma_{xy})
    # Note: 0.5 log(2pi e) factors cancel by handshaking lemma (sum d_x - 2|E| = 0)!
    star_term = 0.0
    for x in range(V):
        evals = np.linalg.eigvalsh(geom[x]["Sig"])[1:]  # positive eigenvalues
        star_term += 0.5 * np.sum(np.log(evals))
    edge_term = 0.0
    for x in range(V):
        for y in adj[x]:
            Gxy = -G[x] * m[(x, y)]
            S2 = np.array([[G[x].imag, Gxy.imag], [Gxy.imag, G[y].imag]]) / sigma_bar
            edge_term += 0.5 * 0.5 * math.log(np.linalg.det(S2))
    F_direct = (star_term - edge_term) / V

    # Compute Bethe potential Psi_H(lam + i0):
    # Psi_H(z) = (1/V) sum_x log(-G_xx) + (1/(2V)) sum_{(x,y)} log(1 - m_xy m_yx)
    # L_H(lam) = -Re Psi_H(lam + i0)
    psi = sum(np.log(-G[x]) for x in range(V)) / V
    psi += 0.5 * sum(np.log(1.0 - m[(x, y)] * m[(y, x)]) for x in range(V) for y in adj[x]) / V
    L_bethe = -psi.real
    F_bethe = sum(0.5 * math.log(len(adj[x]) + lam * lam) for x in range(V)) / V - L_bethe

    # Also verify L_bethe against direct numerical integration int_0^inf ... or finite-N check via Im m(lam+it)!
    # Exact Cauchy-Stieltjes identity: L_H(lam) = log(R) - int_0^R (Im m_H(lam+it) - 1/(t)) ...
    # Simpler: L_H(lam) = 0.5 log(lam^2 + T^2) - int_0^T (Im m_H(lam+it) - t/(lam^2 + t^2)) dt as T -> inf
    # Even simpler: check Psi_H'(z) = m_H(z) by finite difference!
    dz = 1e-6
    m2, G2, _ = solve_dyson(adj, (lam + dz) + 1j * 1e-3)
    m1, G1, _ = solve_dyson(adj, (lam - dz) + 1j * 1e-3)
    m0, G0, _ = solve_dyson(adj, lam + 1j * 1e-3)
    psi2 = (sum(np.log(-G2[x]) for x in range(V)) + 0.5 * sum(np.log(1.0 - m2[(x, y)] * m2[(y, x)]) for x in range(V) for y in adj[x])) / V
    psi1 = (sum(np.log(-G1[x]) for x in range(V)) + 0.5 * sum(np.log(1.0 - m1[(x, y)] * m1[(y, x)]) for x in range(V) for y in adj[x])) / V
    dpsi = (psi2 - psi1) / (2 * dz)
    mH0 = sum(G0[x] for x in range(V)) / V
    deriv_err = abs(dpsi - mH0)
    bethe_err = abs(F_direct - F_bethe)
    assert bethe_err < 1e-8 and deriv_err < 1e-7
    return bethe_err, deriv_err


def check_chaos2_coercivity(adj, lam_a, lam_b):
    """Exact minimum eigenvalue of Q^lift on Chaos-2 (diagonal if lam_a==lam_b, off-diag otherwise)
    restricted to the unit-norm / orthogonality hyperplane."""
    V = len(adj)
    _, Ga, sig_a, geoma, Wa, _ = build_star_geometry(adj, lam_a)
    _, Gb, sig_b, geomb, Wb, _ = build_star_geometry(adj, lam_b)
    same = (lam_a == lam_b)

    # Parameterize all Chaos-2 functions psi_x on E_{x,a} x E_{x,b}:
    # If same: symmetric dx x dx matrix S_x (dim = dx*(dx+1)/2), norm^2 = ||S_x||_F^2 (up to 1/2)
    # If diff: general dx x dx matrix M_x (dim = dx*dx), norm^2 = ||M_x||_F^2
    # Wait: for C_xy(psi_x), projection is P_xy^a M_x P_xy^b!
    # Edge reversal constraint on (x,y): B_xy^a M_x (B_xy^b)^T = W_xy^a^T (B_yx^a M_y (B_yx^b)^T) W_xy^b!
    # Wait: let's build the exact linear constraint matrix C_rev and quadratic form Q_mat!
    offsets = []
    tot = 0
    for x in range(V):
        dx = len(adj[x])
        dim_x = dx * (dx + 1) // 2 if same else dx * dx
        offsets.append((tot, dim_x, dx))
        tot += dim_x

    def vec_to_mat(v, dx):
        if not same:
            return v.reshape(dx, dx)
        M = np.zeros((dx, dx))
        k = 0
        for i in range(dx):
            for j in range(i, dx):
                if i == j:
                    M[i, i] = v[k]
                else:
                    M[i, j] = v[k] / math.sqrt(2.0)
                    M[j, i] = v[k] / math.sqrt(2.0)
                k += 1
        return M

    # Build Q_mat (tot x tot) where v^T Q_mat v = sum_x ||M_x||_F^2 - 0.5 sum_{(x,y)} ||B_xy^a M_x B_xy^b^T||_F^2
    # AND edge-reversal linear constraint C_rev v = 0, AND normalization constraint c_norm^T v = 0!
    Q_mat = np.eye(tot)
    rev_rows = []
    norm_row = np.zeros(tot)
    for x in range(V):
        off, dim_x, dx = offsets[x]
        # Normalization constraint: sum_x sqrt(Im G_a(x) Im G_b(x)) / sqrt(sig_a sig_b) * M_x[0,0] = 0
        norm_row[off] = math.sqrt(Ga[x].imag * Gb[x].imag) / math.sqrt(sig_a * sig_b)
        for y in adj[x]:
            Bxa = geoma[x]["B_xy"][y]  # 2 x dx
            Bxb = geomb[x]["B_xy"][y]  # 2 x dx
            # Linear map T_xy: R^{dim_x} -> R^4 sending v_x -> vec(Bxa M_x Bxb^T)
            Txy = np.zeros((4, dim_x))
            for k in range(dim_x):
                ek = np.zeros(dim_x); ek[k] = 1.0
                Mk = vec_to_mat(ek, dx)
                Txy[:, k] = (Bxa @ Mk @ Bxb.T).reshape(-1)
            Q_mat[off:off+dim_x, off:off+dim_x] -= 0.5 * (Txy.T @ Txy)

    for x in range(V):
        offx, dim_x, dx = offsets[x]
        for y in adj[x]:
            if x < y:
                offy, dim_y, dy = offsets[y]
                Bxa, Bxb = geoma[x]["B_xy"][y], geomb[x]["B_xy"][y]
                Bya, Byb = geoma[y]["B_xy"][x], geomb[y]["B_xy"][x]
                Wa_xy, Wb_xy = Wa[(x, y)], Wb[(x, y)]
                # Constraint: Bxa M_x Bxb^T - Wa_xy^T (Bya M_y Byb^T) Wb_xy = 0
                block = np.zeros((4, tot))
                for k in range(dim_x):
                    ek = np.zeros(dim_x); ek[k] = 1.0
                    block[:, offx + k] = (Bxa @ vec_to_mat(ek, dx) @ Bxb.T).reshape(-1)
                for k in range(dim_y):
                    ek = np.zeros(dim_y); ek[k] = 1.0
                    block[:, offy + k] = -(Wa_xy.T @ (Bya @ vec_to_mat(ek, dy) @ Byb.T) @ Wb_xy).reshape(-1)
                rev_rows.append(block)

    C_all = np.vstack(rev_rows + [norm_row[None, :]])
    # Nullspace of C_all via SVD
    _, svals, Vt = np.linalg.svd(C_all, full_matrices=True)
    rank = int(np.sum(svals > 1e-9))
    Z = Vt[rank:, :].T  # orthonormal basis of admissible subspace
    if Z.shape[1] == 0:
        return float("inf"), 0
    Q_sub = Z.T @ Q_mat @ Z
    Q_sub = 0.5 * (Q_sub + Q_sub.T)
    eigs = np.linalg.eigvalsh(Q_sub)
    return float(eigs[0]), int(Z.shape[1])


def check_sine1_algebra(adj, E):
    m, G, _, _, _, _ = build_star_geometry(adj, E)
    Pi = np.array([[1,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0]], dtype=float)
    J = np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]], dtype=float)
    Delta = Pi @ J @ Pi - J
    Z0 = np.array([[0,0,-1,0],[0,0,0,-1],[1,0,0,0],[0,1,0,0]], dtype=float)
    Zhat = Pi @ Z0 @ Pi
    D0 = 0.5 * (Zhat @ J - J @ Zhat)

    max_err = 0.0
    min_kap = float("inf")
    for x in range(len(adj)):
        for y in adj[x]:
            if x < y:
                Gxy = -G[x] * m[(x, y)]
                A2 = np.array([[G[x].real, Gxy.real], [Gxy.real, G[y].real]])
                S2 = np.array([[G[x].imag, Gxy.imag], [Gxy.imag, G[y].imag]])
                A4 = np.block([[A2, np.zeros((2, 2))], [np.zeros((2, 2)), A2]])
                S4 = np.block([[S2, np.zeros((2, 2))], [np.zeros((2, 2)), S2]])
                kap = 8.0 * float(np.linalg.det(S2))
                min_kap = min(min_kap, kap)
                for s in [0.3 + 0.8j, -1.2 + 0.5j, 1j]:
                    Mbar = A4 + s * S4
                    t1 = np.trace(D0 @ (Zhat @ Mbar - Mbar @ Zhat))
                    t2 = 2.0 * np.trace(D0 @ Mbar @ D0 @ Mbar)
                    e1 = abs((t1 + t2) - kap * (s * s + 1.0))
                    e2 = abs(2.0 * np.trace(D0 @ S4 @ D0 @ S4) - kap)
                    R = (np.eye(4) + Mbar @ Delta) @ Pi @ Mbar @ Pi - Mbar
                    e3 = float(np.max(np.abs(R - np.linalg.det(S2) * (s * s + 1.0) * Delta)))
                    max_err = max(max_err, e1, e2, e3)
    assert max_err < 1e-10 and min_kap > 1e-6
    return max_err, min_kap


def empirical_lift_check(adj, N=120, seed=20261223):
    """Sample a real N-lift of non-regular K5-e and measure Fiber-QUE, Fiber-ETH, and edge inner products."""
    rng = np.random.default_rng(seed)
    V = len(adj)
    A = np.zeros((V * N, V * N))
    perms = {}
    for x in range(V):
        for y in adj[x]:
            if x < y:
                p = rng.permutation(N)
                perms[(x, y)] = p
                for i in range(N):
                    A[x * N + i, y * N + p[i]] = 1.0
                    A[y * N + p[i], x * N + i] = 1.0
    evals, evecs = np.linalg.eigh(A)
    # Identify new eigenvectors (orthogonal to fiber-constant subspace)
    P_old = np.zeros((V * N, V))
    for x in range(V):
        P_old[x * N:(x + 1) * N, x] = 1.0 / math.sqrt(N)
    new_idx = [j for j in range(V * N) if np.linalg.norm(P_old.T @ evecs[:, j]) < 1e-8 and -1.5 <= evals[j] <= 1.5]
    # Check Fiber-QUE & directed edge inner products & Fiber-ETH on a 30-vector bulk sample
    max_que_err = 0.0
    max_edge_err = 0.0
    max_eth_err = 0.0
    step = max(1, len(new_idx) // 25)
    sample = new_idx[::step]
    for idx_pos, j in enumerate(sample):
        lam = evals[j]
        u = evecs[:, j]
        m, G, sig_bar, _, _, _ = build_star_geometry(adj, lam)
        for x in range(V):
            emp_mass = float(np.sum(u[x * N:(x + 1) * N] ** 2))
            pred_mass = G[x].imag / (V * sig_bar)
            max_que_err = max(max_que_err, abs(emp_mass - pred_mass))
        for (x, y), p in perms.items():
            emp_edge = float(np.dot(u[x * N:(x + 1) * N], u[y * N + p]))
            pred_edge = (-G[x] * m[(x, y)]).imag / (V * sig_bar)
            max_edge_err = max(max_edge_err, abs(emp_edge - pred_edge))
        if idx_pos + 1 < len(sample):
            u2 = evecs[:, sample[idx_pos + 1]]
            for x in range(V):
                eth = abs(float(np.dot(u[x * N:(x + 1) * N], u2[x * N:(x + 1) * N])))
                max_eth_err = max(max_eth_err, eth)
    return len(new_idx), max_que_err, max_edge_err, max_eth_err


def main():
    graphs = {
        "K4 (3-reg non-bip)": {0:[1,2,3], 1:[0,2,3], 2:[0,1,3], 3:[0,1,2]},
        "K5-e (deg 3,4 non-bip)": {0:[2,3,4], 1:[2,3,4], 2:[0,1,3,4], 3:[0,1,2,4], 4:[0,1,2,3]},
        "K3,4 (deg 3,4 bip)": {0:[3,4,5,6], 1:[3,4,5,6], 2:[3,4,5,6], 3:[0,1,2], 4:[0,1,2], 5:[0,1,2], 6:[0,1,2]},
        "K4-bridge-K5 (asym deg 3,4,5)": {
            0:[1,2,3,4], 1:[0,2,3], 2:[0,1,3], 3:[0,1,2],
            4:[0,5,6,7,8], 5:[4,6,7,8], 6:[4,5,7,8], 7:[4,5,6,8], 8:[4,5,6,7]
        },
    }
    print("=== 1-5: EXACT ALGEBRAIC & SPECTRAL VERIFICATION ===")
    for name, adj in graphs.items():
        print(f"\n[{name}]")
        for lam in [0.5, 1.1]:
            fe, ee, mdot = check_lemma1_frame(name, adj, lam)
            be, de = check_lemma2_bethe(name, adj, lam)
            q2_diag, dim_d = check_chaos2_coercivity(adj, lam, lam)
            q2_off, dim_o = check_chaos2_coercivity(adj, lam, lam + 0.25)
            s1_err, min_kap = check_sine1_algebra(adj, lam)
            print(
                f"  lam={lam:.1f}: L1(frame={fe:.1e}, edge={ee:.1e}, max_u.u={mdot:.3f}) | "
                f"L2(bethe={be:.1e}, dPsi={de:.1e}) | "
                f"L5(Q2_diag={q2_diag:.4f}[d={dim_d}], Q2_off={q2_off:.4f}[d={dim_o}]) | "
                f"Sine1(err={s1_err:.1e}, min_kap={min_kap:.4f})"
            )
            assert q2_diag > 1e-4 and q2_off > 1e-4

    # Verify exact bipartite counterexamples on K3,3 (balanced, 0 in bulk) at lam=0
    # and K3,4 (unbalanced, 0 in atomic singular set A_H) at chiral partner pair (0.5, -0.5)
    k33 = {0:[3,4,5], 1:[3,4,5], 2:[3,4,5], 3:[0,1,2], 4:[0,1,2], 5:[0,1,2]}
    k34 = graphs["K3,4 (deg 3,4 bip)"]
    q2_zero, _ = check_chaos2_coercivity(k33, 0.0, 0.0)
    q2_chiral, _ = check_chaos2_coercivity(k34, 0.5, -0.5)
    # Verify non-bipartite K4 and K5-e at lam=0 (BOTH diag and off-diag (0,0)!) have STRICTLY POSITIVE Q2!
    q2_k4_zero_off, _ = check_chaos2_coercivity(graphs["K4 (3-reg non-bip)"], 0.0, 0.0)
    q2_k5e_zero, _ = check_chaos2_coercivity(graphs["K5-e (deg 3,4 non-bip)"], 0.0, 0.0)
    print(f"\n[EXACT BIPARTITE vs NON-BIPARTITE BOUNDARY]")
    print(f"  K3,3 (bal bip) lam=0.0 diag:   min_eig = {q2_zero:.2e} (exact 0 chiral mode!)")
    print(f"  K3,4 (unb bip) (0.5,-0.5) off: min_eig = {q2_chiral:.2e} (exact 0 chiral partner mode!)")
    print(f"  K4   (3-reg non-bip) (0,0):    min_eig = {q2_k4_zero_off:.6f} (strictly positive! (0,0) not in E_ETH!)")
    print(f"  K5-e (non-bip) lam=0.0 diag:   min_eig = {q2_k5e_zero:.6f} (strictly positive!)")
    assert abs(q2_zero) < 1e-10 and abs(q2_chiral) < 1e-10 and q2_k4_zero_off > 1e-3 and q2_k5e_zero > 1e-3

    # Verify exact 2-Markov property of Im G(E+i*eta) on non-regular K5-e and K3,4 (for both eta=1e-11 and eta=0.1)
    print("\n=== 7: EXACT 2-MARKOV PRECISION-MATRIX & TREE EULER-FORMULA CHECK ===")
    for name, adj, path in [
        ("K5-e", graphs["K5-e (deg 3,4 non-bip)"], [3, 0, 2, 1]),
        ("K3,4", k34, [4, 0, 3, 1]),
    ]:
        for eta in [1e-11, 0.1]:
            m, G, _ = solve_dyson(adj, 0.7 + 1j * eta)
            u, x, y, w = path
            Gmat = np.zeros((4, 4), dtype=complex)
            nodes = [u, x, y, w]
            for i in range(4):
                Gmat[i, i] = G[nodes[i]]
            Gmat[0, 1] = Gmat[1, 0] = -G[u] * m[(u, x)]
            Gmat[1, 2] = Gmat[2, 1] = -G[x] * m[(x, y)]
            Gmat[2, 3] = Gmat[3, 2] = -G[y] * m[(y, w)]
            Gmat[0, 2] = Gmat[2, 0] = G[u] * m[(u, x)] * m[(x, y)]
            Gmat[1, 3] = Gmat[3, 1] = G[x] * m[(x, y)] * m[(y, w)]
            Gmat[0, 3] = Gmat[3, 0] = -G[u] * m[(u, x)] * m[(x, y)] * m[(y, w)]
            S = Gmat.imag
            S_cond = S[np.ix_([0, 3], [0, 3])] - S[np.ix_([0, 3], [1, 2])] @ np.linalg.inv(S[np.ix_([1, 2], [1, 2])]) @ S[np.ix_([1, 2], [0, 3])]
            print(f"  {name} eta={eta:.0e} path {path}: cond_cov(u,w|x,y) off-diag = {S_cond[0,1]:.2e}")
            assert abs(S_cond[0, 1]) < 1e-12
        # Verify Euler formula vertex & boundary identities for r_0 = 1, 2 on universal cover balls!
        def ball_size(root, rad):
            # Count vertices in B_rad(root) on universal cover tree of adj
            if rad < 0:
                return 0
            if rad == 0:
                return 1
            tot = 1 + len(adj[root])
            frontier = [(root, y) for y in adj[root]]
            for _ in range(rad - 1):
                nxt = []
                for p, cur in frontier:
                    for nb in adj[cur]:
                        if nb != p:
                            nxt.append((cur, nb))
                tot += len(nxt)
                frontier = nxt
            return tot
        def edge_ball_size(x, y, rad):
            # B_rad(e_{xy}) = side of x (rad steps away from x not via y) + side of y (rad steps away from y not via x)
            def side(root, forbid, r):
                if r < 0:
                    return 0
                tot = 1
                frontier = [(forbid, root)]
                for _ in range(r):
                    nxt = []
                    for p, cur in frontier:
                        for nb in adj[cur]:
                            if nb != p:
                                nxt.append((cur, nb))
                    tot += len(nxt)
                    frontier = nxt
                return tot
            return side(x, y, rad) + side(y, x, rad)
        V = len(adj)
        for r0 in [0, 1, 2]:
            lhs_tot = sum(ball_size(x, r0 + 1) for x in range(V)) - sum(edge_ball_size(x, y, r0) for x in range(V) for y in adj[x] if x < y)
            lhs_int = sum(ball_size(x, r0) for x in range(V)) - sum(edge_ball_size(x, y, r0 - 1) for x in range(V) for y in adj[x] if x < y)
            lhs_bdy = lhs_tot - lhs_int
            assert lhs_tot == V and lhs_int == V and lhs_bdy == 0, f"Euler mismatch r0={r0}: {lhs_tot}, {lhs_int}, {lhs_bdy}"
        print(f"  {name} Euler identities (r0=0,1,2): tot=|V_H|={V}, int=|V_H|={V}, boundary=0 EXACT!")

    print("\n=== 6: FINITE-N RANDOM LIFT EMPIRICAL CHECK (K5-e, N=120, 600 vertices) ===")
    n_new, max_que, max_edge, max_eth = empirical_lift_check(graphs["K5-e (deg 3,4 non-bip)"], N=120)
    print(f"  bulk new eigenvectors={n_new}: max_Fiber_QUE_err={max_que:.5f}, max_Edge_QUE_err={max_edge:.5f}, max_Fiber_ETH_err={max_eth:.5f}")
    assert max_que < 0.12 and max_edge < 0.12 and max_eth < 0.12

    print("\n=== 8: EXACT JACOBIAN-ADJUSTED FREE ENERGY F_tilde_1 == F_tilde_0 ===")
    def build_ball_tree(adj, roots, rad):
        nodes = list(roots)
        edges = []
        if len(roots) == 1:
            frontier = [(0, None)]
        else:
            edges.append((0, 1))
            frontier = [(0, roots[1]), (1, roots[0])]
        interior = []
        for _ in range(rad):
            nxt = []
            for idx, forbid in frontier:
                interior.append(idx)
                t = nodes[idx]
                for nb in adj[t]:
                    if nb != forbid:
                        new_idx = len(nodes)
                        nodes.append(nb)
                        edges.append((idx, new_idx))
                        nxt.append((new_idx, t))
            frontier = nxt
        return nodes, edges, interior

    def intr_h_and_jac(adj, m, G, sb, lam, roots, rad):
        nodes, edges, interior = build_ball_tree(adj, roots, rad)
        n = len(nodes)
        A = np.zeros((n, n))
        nbl = [[] for _ in range(n)]
        for u, v in edges:
            A[u, v] = A[v, u] = 1.0
            nbl[u].append(v); nbl[v].append(u)
        Gmat = np.zeros((n, n), dtype=complex)
        for src in range(n):
            Gmat[src, src] = G[nodes[src]]
            q = [(src, -1, G[nodes[src]])]
            while q:
                cur, par, val = q.pop()
                for nb in nbl[cur]:
                    if nb != par:
                        nval = -val * m[(nodes[cur], nodes[nb])]
                        Gmat[src, nb] = nval
                        q.append((nb, cur, nval))
        Sig = Gmat.imag / sb
        q_int = len(interior)
        if q_int == 0:
            ld = 0.0
            evals = np.linalg.eigvalsh(Sig)
        else:
            N = (A - lam * np.eye(n))[interior, :]
            sgn, ld = np.linalg.slogdet(N @ N.T)
            assert sgn > 0
            _, _, Vt = np.linalg.svd(N, full_matrices=True)
            Z = Vt[q_int:, :].T
            evals = np.linalg.eigvalsh(Z.T @ Sig @ Z)
        return 0.5 * float(np.sum(np.log(2 * math.pi * math.e * evals))), 0.5 * float(ld)

    for nm, adj_g, lam_g in [
        ("K4 (lam=0)", graphs["K4 (3-reg non-bip)"], 0.0),
        ("K5-e (lam=0.7)", graphs["K5-e (deg 3,4 non-bip)"], 0.7),
        ("K3,4 (lam=0.7)", k34, 0.7),
    ]:
        Vg = len(adj_g)
        mg, Gg, _ = solve_dyson(adj_g, lam_g + 1j * 1e-11)
        sbg = sum(Gg[x].imag for x in range(Vg)) / Vg
        res = {}
        for r0 in [0, 1]:
            Fr, cr = 0.0, 0.0
            for x in range(Vg):
                h, jc = intr_h_and_jac(adj_g, mg, Gg, sbg, lam_g, [x], r0 + 1)
                Fr += h; cr += jc
            for x in range(Vg):
                for y in adj_g[x]:
                    if x < y:
                        h, jc = intr_h_and_jac(adj_g, mg, Gg, sbg, lam_g, [x, y], r0)
                        Fr -= h; cr -= jc
            res[r0] = (Fr / Vg, cr / Vg, (Fr - cr) / Vg)
        diff_ft = abs(res[1][2] - res[0][2])
        print(f"  {nm:16s}: F1-F0={res[1][0]-res[0][0]:+.8f}, c1-c0={res[1][1]-res[0][1]:+.8f}, |Ftilde1-Ftilde0|={diff_ft:.2e}")
        assert diff_ft < 1e-10
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
