# Code for "A residue proof of the grand canonical BMN Witten index"

Hiroki Hoshina (Liberality Research)

This repository contains the computer checks cited in the paper
*A residue proof of the grand canonical BMN Witten index* (arXiv number to be added).
The version archived at submission will carry a Zenodo DOI (to be added).

The main theorem of the paper is proved analytically (Appendix A of the paper).
The scripts here reproduce the independent checks reported in the paper:
the direct expansion of the unframed height integral, the variable dictionaries
to Komatsu–Lee–Patel and Okazaki, the fixed-point weight dictionary,
and the finite-rank U(3) contour diagnostics.

## Requirements
- Python 3.11 or later. Most scripts use only the standard library; some use `sympy`, `mpmath` or `numpy`.
- For the U(3) certificates: a C++ compiler and GMP (`libgmp-dev`), used by
  `kkkl_degree_four_certificate.py` (compiles `kkkl_laurent_cert.cc`) and `kkkl_binomial_zero.cc`.

## Running
Run each script from the `checks/` directory, for example

```
cd checks
python3 check_height_connected_windows.py
```

Scripts import sibling modules, so do not run them with `python3 -I`.
Appendix B of the paper lists the command and expected output for each claim.

## Scripts cited in the paper
- Height integral and its direct expansion: `check_height_connected_windows.py`, `check_height_face_grid_rank.py`, `check_height_one_rotation.py`, `check_height_hall_littlewood.py`
- Dictionaries: `check_bmn_grand_dictionary.py`, `check_vertex_variable_dictionary.py`, `check_paper_ahat_dictionary.py`
- Finite-rank U(3) diagnostics: `check_kkkl_charge_reflection.py`, `kkkl_fifth_charge_solution.py`, `kkkl_fifth_companion_periods.py`, `kkkl_fifth_partial_span.py`, `kkkl_fifth_vacuum_boundaries.py`

The other files in `checks/` are modules imported by these scripts.

## License
MIT License (see `LICENSE`).
