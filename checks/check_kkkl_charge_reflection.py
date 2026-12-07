"""Exact free-origin and charge-reflection audit; no BM coefficient table input.

KKKL (3.78) supplies the three finite-U(3) coefficients 9, -8, 1.
The symmetry is that of the physical trace, not an assumed trial contour.
Run: python check_kkkl_charge_reflection.py
"""
from collections import Counter
from fractions import Fraction
import json

D = 5
rotations = ((1, 0), (0, 1), (-1, -1))

def plus(a, b):
    return tuple(x + y for x, y in zip(a, b))

def mul(a, b):
    out = Counter()
    for k, c in a.items():
        for l, e in b.items():
            if k[0] + l[0] <= D:
                out[plus(k, l)] += c * e
    return {k: c for k, c in out.items() if c}

def free_origin(colors):
    # f=(x+y-sum p_i p_j+xy)/prod(1-p_i), x=q*m,y=q^2/m.
    f = Counter({(1, 1, 0, 0): 1, (2, -1, 0, 0): 1,
                 (3, 0, 0, 0): 1})
    for a in range(3):
        for b in range(a + 1, 3):
            i, j = plus(rotations[a], rotations[b])
            f[2, 0, i, j] -= 1
    for i, j in rotations:
        f = mul(f, {(n, 0, n*i, n*j): 1 for n in range(D+1)})
    log = Counter()
    for key, c in f.items():
        for r in range(1, D // key[0] + 1):
            log[tuple(r*n for n in key)] += Fraction(colors*c, r)
    # exp(log) as an exact truncated multivariate polynomial.
    out = Counter({(0, 0, 0, 0): Fraction(1)})
    power = dict(out)
    for n in range(1, D+1):
        power = {k: v/n for k, v in mul(power, log).items()}
        out.update(power)
    assert all(v.denominator == 1 for v in out.values())
    return {k: int(v) for k, v in out.items() if v}

def main():
    z = free_origin(3)
    # R exchange: (d,h,i,j) -> (d+h,-h,i,j).
    checked = 0
    for (d,h,i,j), c in z.items():
        if 0 <= d+h <= D:
            assert z.get((d+h,-h,i,j), 0) == c
            checked += 1
    flux_coefficients = [3+6, -2-2-4, 1]
    physical_full = sum(flux_coefficients)
    assert physical_full == 2
    for i,j in rotations:
        assert z[3,2,i,j] == z[5,-2,i,j] == 9
    # This subtraction is bookkeeping, not a new contour prescription.
    residual = physical_full - 9
    assert residual == -7
    assert z[5,-1,0,0] == -24
    print(json.dumps({"status":"PASS", "reflection_pairs_checked":checked,
        "KKKL_3_78_mass2_flux_coefficients":flux_coefficients,
        "physical_full_q5_mass_minus2_character":"2*(s1+s2+s3)",
        "vacuum_origin_q5_mass_minus2_character":"9*(s1+s2+s3)",
        "origin_subtracted_character":"-7*(s1+s2+s3)",
        "vacuum_origin_xy2":z[5,-1,0,0],
        "limitations":["No fifth-order physical cycle determined",
                       "xy^2 physical coefficient not determined"]}, indent=2))

if __name__ == '__main__':
    main()
