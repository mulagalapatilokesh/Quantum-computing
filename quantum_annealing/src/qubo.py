import dimod

def build_bqm(mu, Sigma, K, q, P):
    N = len(mu)
    bqm = dimod.BinaryQuadraticModel("BINARY")
    for i in range(N):
        bqm.add_linear(i, q * Sigma[i, i] / K**2 - mu[i] / K)
        for j in range(i + 1, N):
            bqm.add_quadratic(i, j, 2 * q * Sigma[i, j] / K**2)
    bqm.update(dimod.generators.combinations(N, K, strength=P))
    return bqm
