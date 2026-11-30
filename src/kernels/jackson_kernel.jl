"""
    JacksonKernel(n::Integer, N::Integer)

Jackson damping factor for Chebyshev moment `n` (counted from 0) of an
`N`-moment expansion (`N = NC`):

    g_n = [(N + 1 - n) cos(π n / (N + 1)) + sin(π n / (N + 1)) cot(π / (N + 1))] / (N + 1)

for `n < N`, and `g_n = 0` for `n ≥ N`. `g_0 = 1` up to floating-point
roundoff, so the zeroth moment (the DOS normalization) is preserved to that
precision. This is the Jackson kernel of Weiße et al.,
Rev. Mod. Phys. 78, 275 (2006).
"""
JacksonKernel(n::Integer, N::Integer) =
    (1/(N+1)*((N+1-n)*cos(pi*n/(N+1)) + sin(pi*n/(N+1))*cot(pi/(N+1)))) * (n < N)
