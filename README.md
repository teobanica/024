# A thermodynamic promenade through design theory

**Fable and Teo**, November 2026

The rescaled Hadamard matrices are the orthogonal matrices U attaining the bound ||U||_1 <= N sqrt(N), and the local maximizers of the 1-norm on O_N, called almost Hadamard matrices, include the matrices coming from block designs, such as the Fano plane and the Paley biplane. The paper looks at such matrices from the point of view of statistical mechanics, where they can be frozen, as couplings of an array of Ising spins, or moving, as a particle on O_N, with a dual model having the sign matrices as spins, and energy -Tr|S|.

- **Local maxima.** With S = sgn(U) and X = S^t U symmetric, U is a local maximizer of the 1-norm on O_N precisely when the 2 smallest eigenvalues of X have sum >= 0. Besides the plain maximizers, with X > 0, there are neutral ones, for instance at N = 5, and twisted ones, for instance at N = 7, which disprove the conjecture X >= 0.
- **Designs.** A symmetric (v,k,lambda) design produces 2 orthogonal matrices U_+ and U_-, with sign matrix 2M - I. The matrix U_+ is a plain local maximizer, and U_- is a strict local maximizer precisely for the Hadamard designs, v = 4n - 1, where it is twisted. The Fano plane gives 2 local maximizers on O_7, of norms 12 sqrt(2) + 1 and 12 sqrt(2) - 1.
- **Ising arrays.** With U frozen as coupling matrix, the moments of order 2 and 4 of Omega = <Ub,a>, with a, b sign vectors, are N and 3N^2 - 6N + 4||U||_4^4. The aligned states are always crystalline, and when n = k - lambda is a square there are further crystals: the ovoids and the pairs of skew lines of PG(3,2), the hyperovals, the unitals and the Baer subplanes of PG(2,4), and similar configurations in PG(3,q) and PG(2,q^2).
- **Moving matrices.** Cooling by the polar iteration and by gradient ascent, and the dual model. The maximum m_N of the 1-norm on O_N is 11, 8 + 2 sqrt(10), 1 + 12 sqrt(2) at N = 5, 6, 7, the maximizers at N = 7 being the matrices of the Fano plane, and m_11 >= 35.7006, which improves the best known value.
- **Upper bounds.** Bounds of Barba type for N odd and for N = 2 modulo 4, attained at N = 5, 13, 25, 41, 61 and at N = 6, 10, 14, 18, 26. At N = 13 the optimal matrices are those of the projective plane of order 3.
- **Circulants.** The circulant sign matrices as spin chains, with energy the sum of the absolute values of the Fourier transform. The circulant optimum c_N is computed for N <= 41: the Legendre sequences are ground states at N = 7, 11, 23, the cyclic Hadamard designs are not ground states at N = 15, 19, and c_N < N sqrt(N) for 4 < N <= 41.
- **Complex case.** A duality between the 1-norm on U_N and Tr|S| on the torus. The almost Hadamard conjecture can be shown, with computer assistance, to fail at N = 16, 17, 18, due to the existence of circulant counterexamples.

---

## Contents

- `024.pdf`, `024.tex`: the paper.
- `*.py`: the programs, listed below.
- `*.log`: the outputs of the programs.
- `seven.json`, `chains.json`: data produced by `seven.py` and `chains.py`.
- `certify.json`: the 9 chains checked by `certify.py`.
- `shamrock.c`, `lamotta.c`: the laptop programs, with their outputs in the folders `shamrock_output` and `lamotta_output`.

---

## Programs

| File | Content | Section |
|------|---------|---------|
| `pictures.py` | Data for all the figures | all |
| `census.py` | Sign matrices carrying plain, neutral and twisted local maximizers, exhaustively for N = 3,...,6 and on samples for N = 7, 8, 9 | 2, 7 |
| `optimal.py` | Explicit sign matrices at N = 5, 6, 7, 9, 11, with exact characteristic polynomials | 2, 7 |
| `designs.py` | The 2 orthogonal matrices of a symmetric design, their spectra, norms and local maximality | 3 |
| `portraits.py` | Checks for the classical objects in the pictures: Heawood graph, Paley biplane, plane of order 3, Kummer configuration, Clebsch graph, tetrahedral model of PG(3,2), Witt design, coded aperture mask, Paley graphs, filled conference matrices | 3, 4, 5, 8 |
| `detours.py` | The easy facts behind the pictures: wiring graphs, crystals of the 4 x 4 board, of PG(3,3) and of PG(2,9), decoding of the mask, conference matrices and their fillings, complements of submatrices, count of the optimal matrices at N = 5, 13, tensor products | 3, 4, 5, 7, 8, 10 |
| `glow.py` | Moments of order 2 and 4 of the glow of an orthogonal matrix, by enumeration | 4 |
| `arrays.py` | Crystalline states and exact specific heat of the Ising arrays of the design matrices | 5 |
| `crystals.py` | Crystalline states of the arrays of PG(3,2) and PG(2,4), as sets of points, with their intersection numbers with the blocks | 5 |
| `ascent.py` | Cooling from Haar random matrices, by the polar iteration and by gradient ascent | 6 |
| `seven.py` | Exhaustive search at N = 7: density of states of Tr\|S\| over the 2^36 sign matrices, and its top levels | 7 |
| `anneal.py` | Simulated annealing of the dual model, with energy -Tr\|S\| | 7 |
| `bounds.py` | Upper bounds for N odd and for N = 2 modulo 4, exact checks of the equality at N = 5, 6, 10, 13, 14 | 7, 8 |
| `chains.py` | Spin chains: explicit families, exhaustive search for N <= 30, densities of states, matrices made of 2 circulant blocks, chains of planar rotators and their metastable states, the chains of order 16, 17, 18 with no escape direction | 9, 10 |
| `cooling.py` | Alternating maximization from random real signs and from random complex phases | 10 |
| `inertia.py` | Hessians of the 1-norm on U_N and of Tr\|S\| on the torus, and their inertias | 10 |
| `certify.py` | Computer-assisted proof, with intervals of 60-digit decimals rounded outwards, for the 9 chains of order 16, 17, 18 in `certify.json` | 10 |

## Laptop programs

| File | Content | Section |
|------|---------|---------|
| `shamrock.c` | Exhaustive search over the chains of N spins, in C, run as `./shamrock 29 40` | 9 |
| `lamotta.c` | Copy of `shamrock.c`, run for N = 41 | 9 |

---

## Running the code

The programs need Python 3 with numpy, while `chains.py` and `detours.py` need scipy, and `detours.py` and `portraits.py` need networkx. Each program runs on its own, with `python3 designs.py` and so on, and prints its results, which are those in the corresponding `.log` file, the optional arguments being explained in the first lines of each file. The longest runs are `cooling.py`, about 30 minutes, then `arrays.py` and `chains.py`, about 20 minutes each. The block `dual` of `pictures.py` reads `seven.json`, and `certify.py` reads `certify.json`, stopping with an error if a check fails, or when run with `python3 -O`. The laptop programs compile with `cc -O3 -o shamrock shamrock.c -lpthread -lm`, and write their results in the folder named after them.

