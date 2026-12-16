""" Automatic symmetry detection with a hybridization that breaks symmetries of H_loc.

Minimal version of the Ca2RuO4 model (three t2g orbitals with Kanamori interaction, crystal field and
spin-orbit coupling) where the hybridization comes from a bath in a transverse magnetic field, as after
the staggered seed field of the antiferromagnetic DMFT calculation. The autopartition of H_loc alone splits
every particle number sector in two, which the spin-flip hybridization couples. The automatic symmetries must
then reduce to particle number conservation and agree with conserved_operators=[N] and the dense evaluator. 
This test would fail if the symmetry detection did not take the hybridization into account. """

import numpy as np

from itertools import product

from triqs.operators import n, c, c_dag
from triqs.operators.util.U_matrix import U_matrix_kanamori
from triqs.operators.util.hamiltonians import h_int_kanamori

from triqs_xca.block_sparse_solver import BlockSparseSolver


def test_hyb_sym_ca2ruo4(verbose=False):

    U, J, norb = 4.6, 0.8, 3
    mu = 3.9655 + 0.5 * (5 * U - 10 * J) # N ~ 4
    delta_cf, lamb_soc, h_seed = -1.0, 0.2, 0.1
    beta, w_max, eps = 5.0, 40.0, 1e-8 # w_max above the atomic energy range ~ 31

    # Single block with index spin*norb + orb, orbitals (yz, xz, xy)
    spin_names = ('up', 'do')
    gf_struct = [('0', 2*norb)]
    idx_map = { (sn, on) : ('0', sidx*norb + on) for (sidx, sn), on in product(enumerate(spin_names), range(norb)) }

    h_soc = np.zeros((2*norb, 2*norb), dtype=complex)
    perm = [1, 0, 5, 4, 3, 2] # xz up, yz up, xy do, xz do, yz do, xy up
    h_soc[np.ix_(perm, perm)] = 0.5 * lamb_soc * np.array([
        [  0, -1j,  1j,   0,   0,   0],
        [ 1j,   0,  -1,   0,   0,   0],
        [-1j,  -1,   0,   0,   0,   0],
        [  0,   0,   0,   0,  1j,  1j],
        [  0,   0,   0, -1j,   0,   1],
        [  0,   0,   0, -1j,   1,   0]])
    h_cf = delta_cf * np.diag([0, 0, 1, 0, 0, 1])

    U_mat, Uprime_mat = U_matrix_kanamori(norb, U, J)
    H = h_int_kanamori(spin_names, norb, U_mat, Uprime_mat, J, off_diag=True, map_operator_structure=idx_map)
    N_tot = sum(n('0', a) for a in range(2*norb))
    H += -mu * N_tot + sum((h_soc + h_cf)[a, b] * c_dag('0', a) * c('0', b) for a, b in product(range(2*norb), repeat=2))

    # Hybridization Delta = T G_bath T of a bath with the local one-body terms and a transverse field -h_seed S_x
    s_x = 0.5 * np.kron([[0, 1], [1, 0]], np.eye(norb))
    e_k, U_k = np.linalg.eigh(h_soc + h_cf - h_seed * s_x)
    T = np.diag(np.tile([0.5, 0.5, 1.0], 2))

    def solve(conserved_operators):
        S = BlockSparseSolver(H, beta, w_max, eps, gf_struct, conserved_operators=conserved_operators, verbose=verbose)
        tau = np.array([ float(t) for t in S.mesh_tau ])
        f_tk = -np.exp(-np.outer(tau, e_k)) / (1 + np.exp(-beta * e_k))
        S.Delta_tau['0'].data[:] = np.einsum('ab,bk,tk,ck,cd->tad', T, U_k, f_tk, U_k.conj(), T)
        n_subspaces = S.atom_diag.n_subspaces
        S.solve(max_order=1, tol=1e-6, maxiter=3, verbose=verbose)
        return S, n_subspaces

    S_auto, n_subspaces_H = solve('automatic')
    S_N, _ = solve([N_tot])
    S_dense, _ = solve([])

    partition = lambda ad: { frozenset(f.tolist()) for f in ad.fock_states }

    print(f'automatic subspaces: {n_subspaces_H} from H_loc, {S_auto.atom_diag.n_subspaces} with the hybridization')
    assert n_subspaces_H == 12
    assert partition(S_auto.atom_diag) == partition(S_N.atom_diag)

    for name, S in (('[N]', S_N), ('dense', S_dense)):
        G_diff = np.max(np.abs(S_auto.G_tau['0'].data - S.G_tau['0'].data))
        print(f'max |G_tau automatic - G_tau {name}| = {G_diff:2.2E}')
        assert G_diff < 1e-10


if __name__ == '__main__':
    test_hyb_sym_ca2ruo4()
