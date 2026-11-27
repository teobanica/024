# Code for "A thermodynamic promenade through design theory"

Python 3 with NumPy. Each program prints its results, and the outputs of our runs are in the corresponding `.log` files.

| File | Content | Section |
|---|---|---|
| `census.py` | Sign matrices carrying plain, neutral and twisted local maximizers of the 1-norm on O_N, exhaustively for N = 3,...,6 and on samples for N = 7, 8, 9 | 2, 7 |
| `optimal.py` | Explicit sign matrices at N = 5, 6, 7, 9, 11, with exact characteristic polynomials | 2, 7 |
| `designs.py` | The 2 orthogonal matrices of a symmetric design, their spectra, norms and local maximality | 3 |
| `glow.py` | Moments of order 2 and 4 of the glow of an orthogonal matrix, by enumeration | 4 |
| `arrays.py` | Crystalline states and exact specific heat of the Ising arrays of the design matrices | 5 |
| `crystals.py` | Crystalline states of the arrays of PG(3,2) and of the projective plane of order 4, as sets of points, with their intersection numbers with the blocks | 5 |
| `ascent.py` | Cooling from Haar random matrices, by the polar iteration and by gradient ascent | 6 |
| `seven.py` | Exhaustive search at N = 7: the density of states of the energy Tr\|S\| over the 2^36 sign matrices, and its top levels, with output in `seven.json` | 7 |
| `anneal.py` | Simulated annealing of the Ising model with energy -Tr\|S\| on the sign matrices | 7 |
| `inertia.py` | Hessians of the 1-norm on U_N and of Tr\|S\| on the torus, and their inertias | 10 |
| `certify.py` | Computer-assisted proof, with intervals of 60-digit decimals rounded outwards, that the 9 chains of rotators of orders 16, 17, 18 in `certify.json` (the angles found by `chains.py`, rounded to 12 digits) give local maximizers of the 1-norm on U_N which are not rescaled complex Hadamard matrices: Krawczyk test on boxes of radius 1e-11 and 1e-30, positivity of the phases, energy below N sqrt(N), interval Cholesky decomposition for the Hessian. Fails with an error if a check fails, if a seed is missing, or under `python3 -O`. Output in `certify.log` | 10 |
| `certify.json` | The 9 seeds checked by `certify.py`, with the margins used for the Hessians | 10 |
| `cooling.py` | Alternating maximization from random real signs and from random complex phases | 10 |
| `portraits.py` | Checks for the classical objects in the pictures: Heawood graph, Paley biplane, plane of order 3, Kummer configuration and Clebsch graph, tetrahedral model of PG(3,2), Witt design, coded aperture mask, Paley graphs and filled conference matrices | 3, 4, 5, 8 |
| `bounds.py` | Upper bounds for Tr\|S\| at N odd and at N = 2 modulo 4, and exact checks of the equality at N = 5, 6, 10, 13, 14, with the determinants | 8 |
| `detours.py` | The easy facts behind the portraits: wiring graphs and the splitting of the energy, strongly regular graphs and the crystals of the 4 x 4 board, of PG(3,3) and of PG(2,9), decoding of the mask, conference matrices and all their fillings, complements of the small submatrices of the Hadamard matrices of order 8 and 12, count of the optimal matrices at N = 5, 13, tensor product of the twisted Fano matrix with the Hadamard matrix of order 2 | 3, 4, 5, 7, 8, 10 |
| `chains.py` | Circulant sign matrices as spin chains: explicit families, exhaustive search over the 2^N chains for N <= 30, densities of states, matrices made of 2 circulant blocks, with the equality case of the upper bound up to N = 50; chains of planar rotators, their metastable states, grouped into classes, and the chains of order 16, 17, 18 whose matrices are local maximizers of the 1-norm on the unitary group, with 3 computations of the Hessian for each of them; output in `chains.json` | 9, 10 |
| `shamrock.c` | C version of the exhaustive search over the chains, used here as `./shamrock 29 40`, with output in `shamrock_output` | 9 |
| `lamotta.c` | Copy of `shamrock.c`, used for N = 41, with output in `lamotta_output` | 9 |
| `pictures.py` | Data for all the figures | all |

## Running the code

```
python3 designs.py
python3 census.py
```

and similarly for the other programs, the optional arguments being explained in the first lines of each file. The longest runs are `census.py` (about 10 minutes), `seven.py` (about 10 minutes, on 2 cores), `arrays.py` (about 20 minutes), `cooling.py` (about 30 minutes), `chains.py` (about 20 minutes), `portraits.py` (about 10 minutes) and `certify.py` (about 2 minutes). The block `dual` of `pictures.py` needs the file `seven.json`.
