"""Exact rational-letter dictionary: framed height quotient and BM (B.13).

This compares rational functions, not real integration chambers or a
proof of the all-height local residue hypothesis. Requires SymPy.
"""
import json
import sympy as s

p1,p2,x,Q = s.symbols('p1 p2 x Q')
t = (p1,p2,1/x)
kappa = s.prod(t)
P = s.prod(1-t[i]*t[j] for i in range(3) for j in range(i+1,3))/s.prod(1-a for a in t)
D1 = P/(1-kappa)
height_quotient = D1*(kappa*Q/(1-kappa*Q)-Q/(1-Q))
bm_b13 = x*Q*(1-p1/x)*(1-p2/x)*(1-p1*p2)/((1-x)*(1-p1)*(1-p2)*(1-Q)*(1-p1*p2*Q/x))
assert s.cancel(height_quotient-bm_b13) == 0
assert s.cancel(height_quotient+bm_b13) != 0
assert s.cancel(height_quotient-bm_b13.subs(Q,-Q)) != 0
assert s.cancel(s.diff(bm_b13,Q).subs(Q,0)+P) == 0
print(json.dumps({"status":"PASS", "map":{"t1":"p1","t2":"p2","t3":"x^(-1)","u":"Q","kappa":"p1*p2/x","BM_y":"kappa*Q"},
    "comparison":"rational plethystic letters; difference identically zero",
    "one_box":"[Q] = -P", "negative_controls":["overall sign","Q -> -Q"],
    "scope":"No equality of real chambers or physical finite-N contours asserted"},indent=2))
