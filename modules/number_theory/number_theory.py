"""
Number Theory — Algorithms Encyclopedia (Module 7/8)
====================================================

Pure Python 3 standard library, implemented from scratch.

Contents
--------
* Sieves: Eratosthenes (odd-only bytearray), linear sieve, segmented sieve
* Primality: deterministic Miller-Rabin for n < 2**64 (+ probabilistic beyond)
* Factorisation: Pollard's Rho (Brent variant) + trial-division front end
* Euclid: gcd, extended gcd, modular inverse, CRT (pairwise / Garner-style)
* Fast modular exponentiation (binary exponentiation, from scratch)
* Euler's totient: single value + sieve; Moebius function + sieve
* Prime counting pi(x): Meissel-Lehmer algorithm
* Discrete logarithm: baby-step giant-step
* RSA: textbook keygen / encrypt / decrypt + an OAEP-*like* padding demo
* Diffie-Hellman key exchange (incl. safe-prime parameter generation)
* Shamir secret sharing over GF(257) (bytes) and over a general prime field
* FFT (iterative Cooley-Tukey) and NTT (998244353) polynomial multiplication
* Karatsuba multiplication (integers and polynomials)
* Combinatorics: nCr mod prime via Lucas' theorem (+ factorial tables)

Complexity notes are given per function.  ``n`` is the numeric value,
``N`` a sieve bound, ``k`` the bit-length (k = log2 n).

WARNING — EDUCATIONAL CRYPTOGRAPHY
----------------------------------
The RSA / Diffie-Hellman / Shamir code here is for learning how the maths
works.  It is NOT production cryptography: key generation uses Python's
``random``/``secrets`` only for demonstration, there is no side-channel
(timing / cache) protection, no constant-time arithmetic, the padding is
"OAEP-like" rather than a vetted OAEP implementation, and parameter sizes
in the demos are far too small.  For real systems use a maintained library
(e.g. ``cryptography``) with standard parameters.
"""

from __future__ import annotations

import cmath
import hashlib
import math
import random
import secrets
from functools import lru_cache

__all__ = [
    "sieve_eratosthenes", "sieve_linear", "sieve_segmented", "is_prime_small",
    "miller_rabin", "is_prime", "pollard_rho", "factorize", "factorize_dict",
    "gcd", "extended_gcd", "mod_inverse", "crt", "fast_pow", "fast_pow_mod",
    "euler_totient", "totient_sieve", "mobius", "mobius_sieve",
    "prime_pi", "discrete_log",
    "rsa_generate_keypair", "rsa_encrypt_int", "rsa_decrypt_int",
    "rsa_oaep_encrypt", "rsa_oaep_decrypt",
    "dh_generate_params", "dh_keypair", "dh_shared_secret",
    "shamir_split_bytes", "shamir_recover_bytes",
    "shamir_split_int", "shamir_recover_int",
    "fft", "ifft", "convolve_fft", "ntt", "convolve_ntt",
    "karatsuba_int", "karatsuba_poly", "multiply_polynomials_naive",
    "ncr_mod_prime", "lucas_ncr", "small_primes_upto",
]


# ===========================================================================
# 1. Sieves
# ===========================================================================
# Eratosthenes:  O(N log log N) time, O(N) bits-ish memory (bytearray).
# Linear sieve:  O(N) time, O(N) memory; each composite marked exactly once
#                by its smallest prime factor, so it also yields spf/phi/mu.
# Segmented:     O((R-L) log log R + sqrt(R)) time, O(sqrt(R) + (R-L)) memory;
#                the only way to list primes in [L, R] when R is huge.

def sieve_eratosthenes(n: int) -> list[int]:
    """All primes <= n via the classic sieve (odd-only storage).

    Time O(n log log n), memory O(n/2) bytes.
    Slice assignment does the marking in C, which is why this beats a
    hand-written marking loop by an order of magnitude in Python.
    """
    if n < 2:
        return []
    size = (n + 1) // 2                     # index i <-> number 2*i+1
    is_comp = bytearray(size)
    is_comp[0] = 1                          # 1 is not prime
    limit = int(n ** 0.5)
    for p in range(3, limit + 1, 2):
        if not is_comp[p // 2]:
            start = p * p // 2
            step = p
            count = (size - 1 - start) // step + 1
            if count > 0:
                is_comp[start::step] = b"\x01" * count
    return [2] + [2 * i + 1 for i in range(1, size) if not is_comp[i]]


def sieve_linear(n: int) -> dict:
    """Linear (Euler) sieve up to n.

    Returns dict with ``primes``, ``spf`` (smallest prime factor),
    ``phi`` (Euler totient) and ``mu`` (Moebius) arrays of length n+1.
    Time O(n), memory O(n).  Every composite is crossed out exactly once,
    by its smallest prime factor — that invariant is what lets phi/mu be
    updated in O(1) amortised per number.
    """
    spf = [0] * (n + 1)
    phi = [0] * (n + 1)
    mu = [0] * (n + 1)
    primes: list[int] = []
    if n >= 1:
        phi[1] = 1
        mu[1] = 1
        spf[1] = 1
    for i in range(2, n + 1):
        if spf[i] == 0:                     # i is prime
            spf[i] = i
            primes.append(i)
            phi[i] = i - 1
            mu[i] = -1
        for p in primes:
            v = i * p
            if v > n:
                break
            spf[v] = p
            if p == spf[i]:                 # p already divides i
                phi[v] = phi[i] * p
                mu[v] = 0                   # squared prime factor
                break
            phi[v] = phi[i] * (p - 1)
            mu[v] = -mu[i]
    return {"primes": primes, "spf": spf, "phi": phi, "mu": mu}


def sieve_segmented(lo: int, hi: int) -> list[int]:
    """All primes in [lo, hi] (inclusive) with a segmented sieve.

    Time O((hi-lo) log log hi + sqrt(hi)), memory O(hi-lo + sqrt(hi)).
    Works for hi ~ 10**12+ as long as the interval itself is modest.
    """
    if hi < 2 or lo > hi:
        return []
    lo = max(lo, 2)
    base = sieve_eratosthenes(int(hi ** 0.5) + 1)
    size = hi - lo + 1
    is_comp = bytearray(size)
    for p in base:
        # first multiple of p in [lo, hi], but not p itself
        start = max(p * p, ((lo + p - 1) // p) * p)
        if start > hi:
            continue
        count = (hi - start) // p + 1
        is_comp[start - lo::p] = b"\x01" * count
    return [lo + i for i in range(size) if not is_comp[i]]


def small_primes_upto(n: int) -> list[int]:
    """Convenience alias used by several routines below."""
    return sieve_eratosthenes(n)


# Precomputed small primes for trial division / Miller-Rabin front end.
_SMALL_PRIMES = sieve_eratosthenes(1000)


def is_prime_small(n: int) -> bool:
    """Trial division up to sqrt(n).  O(sqrt(n) / log n) divisions.

    Only sensible for n < ~10**12; kept as the naive reference oracle.
    """
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if p * p > n:
            return True
        if n % p == 0:
            return n == p
    d = _SMALL_PRIMES[-1] + 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


# ===========================================================================
# 2. Miller-Rabin primality test
# ===========================================================================
# Write n-1 = d * 2**s with d odd.  For prime n and any a not divisible by
# n, either a**d == 1 (mod n) or a**(d*2**r) == -1 for some r < s.
# A composite passing for base a is a strong pseudoprime to base a.
# Testing the first 12 prime bases is *deterministic* for n < 3.3e24,
# hence certainly for all n < 2**64.  Time O(k^3) naive / O(k) modular
# multiplications of k-bit numbers per base.

_MR_BASES_64 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def miller_rabin(n: int, bases=None) -> bool:
    """Deterministic Miller-Rabin for n < 2**64.

    For larger n, pass explicit ``bases`` or accept the default 12 prime
    bases plus extra random rounds via :func:`is_prime`.
    """
    if n < 2:
        return False
    for p in _MR_BASES_64:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (bases if bases is not None else _MR_BASES_64):
        if a % n == 0:
            continue
        x = pow(a, d, n)                    # builtin pow is C-speed modpow
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False                    # definitely composite
    return True


def is_prime(n: int, rounds: int = 16) -> bool:
    """Primality test: exact below 2**64, probabilistic (error < 4**-rounds
    for random bases) above it.  Use this for RSA-sized candidates."""
    if n < 2 ** 64:
        return miller_rabin(n)
    if not miller_rabin(n):
        return False
    rng = random.SystemRandom()
    extra = [rng.randrange(2, n - 1) for _ in range(rounds)]
    return miller_rabin(n, bases=extra)


def _random_prime(bits: int, rng: random.Random | None = None) -> int:
    """Random prime with exactly ``bits`` bits (top bit set, odd).

    Expected ~ (bits * ln 2)/2 odd candidates by the prime number theorem.
    Educational only — see module warning.
    """
    if bits < 2:
        raise ValueError("bits must be >= 2")
    while True:
        if rng is None:
            cand = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        else:
            cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_prime(cand):
            return cand


# ===========================================================================
# 3. Pollard's Rho factorisation (Brent's cycle improvement)
# ===========================================================================
# Expected O(n**1/4) modular multiplications to find the smallest factor p
# (birthday bound: a collision mod p appears after ~sqrt(p) steps).
# Brent's variant batches gcd computations: one gcd per block of m steps.
# Trial division by small primes first removes trivial factors cheaply.

def _pollard_rho_brent(n: int, rng: random.Random) -> int:
    """Return a non-trivial factor of composite odd n."""
    if n % 2 == 0:
        return 2
    while True:                             # retry with fresh polynomial
        y = rng.randrange(1, n)
        c = rng.randrange(1, n)
        m = 128
        g = r = q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:                          # block overshot: redo stepwise
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if g != n:
            return g
        # else: unlucky polynomial, loop with new y, c


def pollard_rho(n: int, seed: int | None = None) -> int:
    """One non-trivial factor of n (n itself if n is prime)."""
    if n < 2:
        raise ValueError("pollard_rho needs n >= 2")
    if is_prime(n):
        return n
    rng = random.Random(seed)
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return p
    return _pollard_rho_brent(n, rng)


def factorize(n: int, seed: int | None = None) -> list[int]:
    """Sorted list of prime factors of n with multiplicity.

    factorize(360) == [2, 2, 2, 3, 3, 5].  Expected time dominated by the
    largest prime factor p: O(sqrt(p)) modular multiplications.
    """
    if n < 1:
        raise ValueError("factorize needs n >= 1")
    if n == 1:
        return []
    rng = random.Random(seed)
    out: list[int] = []
    stack = [n]
    while stack:
        v = stack.pop()
        if v == 1:
            continue
        if is_prime(v):
            out.append(v)
            continue
        # strip small factors first (cheap, and Rho hates tiny factors)
        split = None
        for p in _SMALL_PRIMES:
            if p * p > v:
                break
            if v % p == 0:
                split = p
                break
        if split is None:
            split = _pollard_rho_brent(v, rng)
        stack.append(split)
        stack.append(v // split)
    return sorted(out)


def factorize_dict(n: int, seed: int | None = None) -> dict[int, int]:
    """{prime: exponent} form, e.g. factorize_dict(360) == {2:3, 3:2, 5:1}."""
    result: dict[int, int] = {}
    for p in factorize(n, seed=seed):
        result[p] = result.get(p, 0) + 1
    return result


# ===========================================================================
# 4. Euclid, modular inverse, CRT, fast exponentiation
# ===========================================================================
# Euclid: O(k) division steps for k-bit inputs (Fibonacci worst case).
# Extended Euclid also yields Bezout coefficients x, y with ax + by = gcd.
# CRT: pairwise merging handles non-coprime moduli (checks consistency).
# Binary exponentiation: O(log e) multiplications.

def gcd(a: int, b: int) -> int:
    """Greatest common divisor, from scratch (Euclid).  gcd(0, 0) == 0."""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, x, y) with a*x + b*y == g == gcd(a, b), g >= 0."""
    if b == 0:
        return (abs(a), 1 if a >= 0 else -1, 0)
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def mod_inverse(a: int, m: int) -> int:
    """x in [0, m) with a*x == 1 (mod m).  Raises if gcd(a, m) != 1."""
    if m <= 1:
        raise ValueError("modulus must be > 1")
    g, x, _ = extended_gcd(a % m, m)
    if g != 1:
        raise ValueError(f"{a} has no inverse modulo {m} (gcd={g})")
    return x % m


def crt(remainders: list[int], moduli: list[int]) -> tuple[int, int]:
    """Chinese Remainder Theorem by pairwise merging.

    Solve x == r_i (mod m_i).  Returns (x, L) where L = lcm of the moduli
    and x is the least non-negative solution; all solutions are x + t*L.
    Moduli need not be coprime, but the system must be consistent:
    r_i == r_j (mod gcd(m_i, m_j)) for all i, j, else ValueError.
    Time O(k^2) arithmetic ops for k congruences (big-int sizes grow).
    """
    if len(remainders) != len(moduli) or not moduli:
        raise ValueError("need equally many, non-zero remainders/moduli")
    x, m = remainders[0] % moduli[0], moduli[0]
    if m <= 0:
        raise ValueError("moduli must be positive")
    for r, mod in zip(remainders[1:], moduli[1:]):
        if mod <= 0:
            raise ValueError("moduli must be positive")
        r %= mod
        g, p, _ = extended_gcd(m, mod)      # p*m == g (mod mod)
        diff = r - x
        if diff % g != 0:
            raise ValueError("inconsistent congruences")
        lcm = m // g * mod
        # t solves m*t == diff (mod mod)  ->  t = p * (diff/g) mod (mod/g)
        t = (p * (diff // g)) % (mod // g)
        x = (x + m * t) % lcm
        m = lcm
    return x, m


def fast_pow(base: int, exp: int) -> int:
    """base**exp by binary exponentiation.  O(log exp) multiplications.

    (Python's built-in ``**``/``pow`` do the same in C and are faster;
    this exists to show the algorithm and is used where clarity matters.)
    """
    if exp < 0:
        raise ValueError("negative exponent: use fast_pow_mod / fractions")
    result = 1
    b, e = base, exp
    while e:
        if e & 1:
            result *= b
        b *= b
        e >>= 1
    return result


def fast_pow_mod(base: int, exp: int, mod: int) -> int:
    """(base**exp) % mod by binary exponentiation, reducing every step so
    intermediates stay below mod**2.  O(log exp) modular multiplications.
    Negative exp is handled via the modular inverse when it exists."""
    if mod <= 0:
        raise ValueError("modulus must be positive")
    if mod == 1:
        return 0
    if exp < 0:
        base = mod_inverse(base, mod)
        exp = -exp
    result = 1 % mod
    b = base % mod
    e = exp
    while e:
        if e & 1:
            result = result * b % mod
        b = b * b % mod
        e >>= 1
    return result


# ===========================================================================
# 5. Totient and Moebius
# ===========================================================================
# phi(n) = n * prod_{p|n} (1 - 1/p).  Single value: factorise (Pollard Rho)
# then apply the product.  Sieve: O(N log log N) classic / O(N) linear.
# mu(n): 0 if a squared prime divides n, else (-1)**(#distinct primes).

def euler_totient(n: int) -> int:
    """phi(n): count of 1 <= k <= n with gcd(k, n) == 1.  phi(1) == 1."""
    if n < 1:
        raise ValueError("phi needs n >= 1")
    result = n
    for p in factorize_dict(n):
        result -= result // p
    return result


def totient_sieve(n: int) -> list[int]:
    """phi[0..n] in O(n log log n): start phi[i]=i, for each prime p
    subtract phi[i]//p from every multiple i of p."""
    phi = list(range(n + 1))
    for p in range(2, n + 1):
        if phi[p] == p:                     # p prime
            for multiple in range(p, n + 1, p):
                phi[multiple] -= phi[multiple] // p
    if n >= 1:
        phi[1] = 1
    return phi


def mobius(n: int) -> int:
    """mu(n) in {-1, 0, 1} via factorisation."""
    if n < 1:
        raise ValueError("mu needs n >= 1")
    factors = factorize_dict(n)
    if any(e > 1 for e in factors.values()):
        return 0
    return -1 if len(factors) % 2 else 1


def mobius_sieve(n: int) -> list[int]:
    """mu[0..n] from the linear sieve, O(n)."""
    return sieve_linear(n)["mu"]


# ===========================================================================
# 6. Prime counting pi(x) — Meissel-Lehmer
# ===========================================================================
# pi(x) = #{primes <= x}.  Lehmer's algorithm runs in roughly
# O(x**(2/3) / log x) time and O(x**(1/2)) memory — pi(10**11) is feasible
# in seconds-to-minutes in CPython, pi(10**8) in well under a second.
# Core identity: phi(x, a) counts numbers <= x coprime to the first a
# primes; phi(x, a) = phi(x, a-1) - phi(x/p_a, a-1), phi(x, 0) = floor(x).

_LEHMER_LIMIT = 5_000_000
_lehmer_primes: list[int] | None = None
_lehmer_pi_small: list[int] | None = None


def _lehmer_setup() -> None:
    global _lehmer_primes, _lehmer_pi_small
    if _lehmer_primes is not None:
        return
    _lehmer_primes = sieve_eratosthenes(_LEHMER_LIMIT)
    pi = [0] * (_LEHMER_LIMIT + 1)
    count = 0
    prev = 0
    for p in _lehmer_primes:                # pi is constant between primes
        pi[prev:p] = [count] * (p - prev)
        count += 1
        prev = p
    pi[prev:] = [count] * (_LEHMER_LIMIT + 1 - prev)
    _lehmer_pi_small = pi


@lru_cache(maxsize=None)
def _phi_lehmer(x: int, a: int) -> int:
    """Count of integers in [1, x] coprime to the first a primes."""
    if a == 0:
        return x
    if a <= 6:
        # Periodic pattern with period 2*3*5*7*11*13 = 30030 would also
        # work; plain recursion is fine because a is tiny here.
        if x < 2:
            return x
        return _phi_lehmer(x, a - 1) - _phi_lehmer(x // _lehmer_primes[a - 1], a - 1)
    p = _lehmer_primes[a - 1]
    if p >= x:
        return 1
    if x <= _LEHMER_LIMIT and p * p > x:
        # A composite coprime to the first a primes would need two prime
        # factors > p, hence exceed p**2 > x.  So what remains is exactly
        # 1 and the primes in (p, x]: phi = 1 + pi(x) - a.
        return _lehmer_pi_small[x] - a + 1
    return _phi_lehmer(x, a - 1) - _phi_lehmer(x // p, a - 1)


def prime_pi(x: int) -> int:
    """pi(x) for x >= 0 via Meissel-Lehmer (exact, not an approximation)."""
    if x < 2:
        return 0
    _lehmer_setup()
    if x <= _LEHMER_LIMIT:
        return _lehmer_pi_small[x]          # type: ignore[index]
    primes = _lehmer_primes                 # type: ignore[assignment]
    a = prime_pi(int(round(x ** 0.25)))
    b = prime_pi(int(math.isqrt(x)))
    c = prime_pi(int(round(x ** (1.0 / 3.0))))
    total = _phi_lehmer(x, a) + (b + a - 2) * (b - a + 1) // 2
    for i in range(a, b):
        w = x // primes[i]
        b_w = prime_pi(int(math.isqrt(w)))
        total -= prime_pi(w)
        if i < c:
            for j in range(i, b_w):
                total -= prime_pi(w // primes[j]) - j
    return total


# ===========================================================================
# 7. Discrete logarithm — baby-step giant-step
# ===========================================================================
# Solve g**x == h (mod p).  Write x = i*m + j with m = ceil(sqrt(p)):
# g**j == h * (g**-m)**i.  Table of LHS for j=0..m-1 (baby steps), scan
# i (giant steps).  Time/memory O(sqrt(p)) — exponential in bit-length,
# which is exactly why DH/RSA-sized groups are (believed) hard.

def discrete_log(g: int, h: int, p: int) -> int | None:
    """Smallest x >= 0 with g**x == h (mod p), or None if none exists
    (within one full period).  Assumes p prime or g coprime to p for the
    inverse step; works for composite p when gcd(g, p) == 1."""
    if p <= 1:
        raise ValueError("modulus must be > 1")
    g %= p
    h %= p
    if h == 1 % p:
        return 0
    if g == 0:
        return 1 if h == 0 else None
    # Write x = i*m + j (0 <= j < m):  g**j == h * (g**-m)**i.
    # Scanning i upwards and keeping the smallest j per table value makes
    # the first hit the smallest non-negative solution.
    m = math.isqrt(p) + 1
    table: dict[int, int] = {}
    cur = 1
    for j in range(m):                      # baby steps: g**j
        if cur not in table:
            table[cur] = j
        cur = cur * g % p
    factor = mod_inverse(fast_pow_mod(g, m, p), p)   # g**-m
    cur = h
    for i in range(m + 1):                  # giant steps: h * (g**-m)**i
        if cur in table:
            x = i * m + table[cur]
            if fast_pow_mod(g, x, p) == h:
                return x
        cur = cur * factor % p
    return None


# ===========================================================================
# 8. RSA (textbook) + OAEP-like padding demo  — EDUCATIONAL ONLY
# ===========================================================================
# Keygen: primes p, q; n = p*q; phi = (p-1)(q-1); e coprime to phi
# (65537 = 2**16+1, prime, fast to exponentiate); d = e**-1 mod phi.
# Encrypt c = m**e mod n, decrypt m = c**d mod n (Euler / CRT argument).
# Textbook RSA is deterministic and malleable: equal plaintexts give equal
# ciphertexts, and (m*s)**e = m**e * s**e.  Real RSA always uses randomised
# padding (OAEP for encryption, PSS for signatures) — see note below.

def rsa_generate_keypair(bits: int = 512, e: int = 65537,
                         rng: random.Random | None = None) -> dict:
    """Generate an RSA keypair with a ``bits``-bit modulus (approx).

    Returns dict(n, e, d, p, q, phi).  ``bits`` here is a demo size;
    production RSA uses >= 2048 bits (and usually not RSA at all for new
    designs).  Educational only.
    """
    if bits < 64:
        raise ValueError("use at least 64 bits even for a demo")
    while True:
        p = _random_prime(bits // 2, rng)
        q = _random_prime(bits - bits // 2, rng)
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if gcd(e, phi) == 1:
            break
    return {"n": p * q, "e": e, "d": mod_inverse(e, phi),
            "p": p, "q": q, "phi": phi}


def rsa_encrypt_int(m: int, e: int, n: int) -> int:
    """Textbook RSA encryption of an integer 0 <= m < n."""
    if not 0 <= m < n:
        raise ValueError("message representative out of range")
    return fast_pow_mod(m, e, n)


def rsa_decrypt_int(c: int, d: int, n: int) -> int:
    """Textbook RSA decryption.  (No CRT speedup / blinding — demo.)"""
    if not 0 <= c < n:
        raise ValueError("ciphertext representative out of range")
    return fast_pow_mod(c, d, n)


# --- OAEP-like padding ------------------------------------------------------
# Real EME-OAEP (RFC 8017): DB = lHash || PS(0x00..) || 0x01 || M, masked
# with MGF1(seed), seed masked with MGF1(maskedDB), EM = 0x00 || maskedSeed
# || maskedDB.  The code below follows that structure with SHA-256 and
# MGF1-SHA256 so the *shape* is faithful, but it has not been audited, is
# not constant-time, error handling is not oracle-proof, and it must not
# be used to protect real data.  It exists to show *why* padding matters:
# the same message encrypts differently every time (random seed).

_HASH_LEN = 32                              # SHA-256 output length


def _mgf1(seed: bytes, length: int) -> bytes:
    """MGF1 mask generation function with SHA-256 (RFC 8017 §B.2.1)."""
    out = b""
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        counter += 1
    return out[:length]


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def rsa_oaep_encrypt(message: bytes, e: int, n: int, label: bytes = b"",
                     rng: random.Random | None = None) -> bytes:
    """OAEP-like encrypt ``message``; returns k-byte ciphertext.

    Max message length k - 2*hLen - 2 where k = byte length of n.
    Educational only — see section header.
    """
    k = (n.bit_length() + 7) // 8
    if len(message) > k - 2 * _HASH_LEN - 2:
        raise ValueError("message too long for this key / hash")
    l_hash = hashlib.sha256(label).digest()
    ps = b"\x00" * (k - len(message) - 2 * _HASH_LEN - 2)
    db = l_hash + ps + b"\x01" + message
    seed = (rng.randbytes(_HASH_LEN) if rng is not None
            else secrets.token_bytes(_HASH_LEN))
    masked_db = _xor_bytes(db, _mgf1(seed, k - _HASH_LEN - 1))
    masked_seed = _xor_bytes(seed, _mgf1(masked_db, _HASH_LEN))
    em = b"\x00" + masked_seed + masked_db
    c = rsa_encrypt_int(int.from_bytes(em, "big"), e, n)
    return c.to_bytes(k, "big")


def rsa_oaep_decrypt(ciphertext: bytes, d: int, n: int,
                     label: bytes = b"") -> bytes:
    """Inverse of :func:`rsa_oaep_encrypt`.  Raises ValueError on any
    padding inconsistency (a real implementation must make all failures
    indistinguishable — this demo does not, another reason it is not
    production code)."""
    k = (n.bit_length() + 7) // 8
    if len(ciphertext) != k or k < 2 * _HASH_LEN + 2:
        raise ValueError("decryption error")
    em = rsa_decrypt_int(int.from_bytes(ciphertext, "big"), d, n)
    em_bytes = em.to_bytes(k, "big")
    if em_bytes[0] != 0:
        raise ValueError("decryption error")
    masked_seed = em_bytes[1:1 + _HASH_LEN]
    masked_db = em_bytes[1 + _HASH_LEN:]
    seed = _xor_bytes(masked_seed, _mgf1(masked_db, _HASH_LEN))
    db = _xor_bytes(masked_db, _mgf1(seed, k - _HASH_LEN - 1))
    if db[:_HASH_LEN] != hashlib.sha256(label).digest():
        raise ValueError("decryption error")
    rest = db[_HASH_LEN:]
    idx = rest.find(b"\x01")
    if idx < 0 or any(rest[:idx]):
        raise ValueError("decryption error")
    return rest[idx + 1:]


# ===========================================================================
# 9. Diffie-Hellman  — EDUCATIONAL ONLY
# ===========================================================================
# Public parameters: prime p, generator g.  Alice picks secret a, sends
# A = g**a mod p; Bob sends B = g**b mod p; both compute g**(ab) mod p.
# Security rests on the discrete-log / CDH problem in the group.  Real DH
# uses standardised groups (RFC 3526 / 7919) or elliptic curves (X25519),
# validates peer public values, and feeds the shared secret through a KDF.
# None of that hardening is here; this shows the arithmetic.

def dh_generate_params(bits: int = 256,
                       rng: random.Random | None = None) -> tuple[int, int]:
    """(p, g) with p a safe prime (p = 2q+1, q prime) and g a generator
    of the order-q subgroup (g=4 is a quadratic residue, so its order
    divides q; g != 1 forces order exactly q).  Slow for large bits —
    safe-prime search is the expensive part, which is why real systems
    use precomputed standard groups."""
    while True:
        q = _random_prime(bits - 1, rng)
        p = 2 * q + 1
        if is_prime(p):
            return p, 4


def dh_keypair(p: int, g: int,
               rng: random.Random | None = None) -> tuple[int, int]:
    """(private, public) with private uniform in [2, p-2]."""
    private = (rng.randrange(2, p - 1) if rng is not None
               else secrets.randbelow(p - 3) + 2)
    return private, fast_pow_mod(g, private, p)


def dh_shared_secret(peer_public: int, private: int, p: int) -> int:
    """peer_public**private mod p.  (Validate peer_public in real code:
    2 <= y <= p-2 and y**q == 1 for the subgroup — omitted here.)"""
    if not 1 < peer_public < p:
        raise ValueError("peer public value out of range")
    return fast_pow_mod(peer_public, private, p)


# ===========================================================================
# 10. Shamir secret sharing
# ===========================================================================
# Pick a random degree-(t-1) polynomial over a field with f(0) = secret.
# Share i is (i, f(i)).  Any t shares interpolate f (Lagrange at x=0);
# t-1 shares give zero information about f(0) (information-theoretic).
# Byte version works in GF(257): 257 is prime and > 255, so every byte is
# a field element; share y-values may be 256, hence shares are int lists,
# not bytes.  (Production byte-wise Shamir usually uses GF(2**8).)

def _lagrange_at_zero(xs: list[int], ys: list[int], prime: int) -> int:
    """Interpolate at x=0 the unique degree < len(xs) polynomial through
    (xs, ys) over GF(prime).  O(t^2) field operations."""
    total = 0
    t = len(xs)
    for i in range(t):
        num, den = 1, 1
        for j in range(t):
            if i == j:
                continue
            num = num * (-xs[j]) % prime
            den = den * (xs[i] - xs[j]) % prime
        total = (total + ys[i] * num % prime
                 * mod_inverse(den, prime)) % prime
    return total


def shamir_split_int(secret: int, threshold: int, shares: int, prime: int,
                     rng: random.Random | None = None) -> list[tuple[int, int]]:
    """Split integer ``secret`` (0 <= secret < prime) into ``shares``
    shares, any ``threshold`` of which recover it.  Shares are (x, y)
    with x = 1..shares; requires shares < prime."""
    if not 1 <= threshold <= shares < prime:
        raise ValueError("need 1 <= threshold <= shares < prime")
    if not is_prime(prime):
        raise ValueError("prime must be prime")
    if not 0 <= secret < prime:
        raise ValueError("secret out of field range")
    rand = rng or random.SystemRandom()
    coeffs = [secret] + [rand.randrange(prime) for _ in range(threshold - 1)]
    result = []
    for x in range(1, shares + 1):
        y, x_pow = 0, 1                    # Horner would do; powers clearer
        for c in coeffs:
            y = (y + c * x_pow) % prime
            x_pow = x_pow * x % prime
        result.append((x, y))
    return result


def shamir_recover_int(shares: list[tuple[int, int]], prime: int) -> int:
    """Recover the secret from >= threshold shares over GF(prime).
    With fewer than threshold shares this returns a wrong (but uniformly
    random-looking) value — Shamir gives no error detection by itself."""
    xs = [x for x, _ in shares]
    if len(set(xs)) != len(xs) or 0 in xs:
        raise ValueError("share x-coordinates must be distinct and non-zero")
    return _lagrange_at_zero(xs, [y for _, y in shares], prime)


_GF257 = 257


def shamir_split_bytes(secret: bytes, threshold: int, shares: int,
                       rng: random.Random | None = None
                       ) -> list[tuple[int, list[int]]]:
    """Split ``secret`` byte-wise over GF(257).

    Returns [(x, [y_byte0, y_byte1, ...]), ...]; each y in 0..256.
    Any ``threshold`` shares recover the exact bytes; fewer reveal
    nothing (per-byte independent polynomials)."""
    if not 1 <= threshold <= shares < _GF257:
        raise ValueError("need 1 <= threshold <= shares < 257")
    rand = rng or random.SystemRandom()
    # coeffs[byte_index] = [secret_byte, a1, a2, ...]
    polys = [[b] + [rand.randrange(_GF257) for _ in range(threshold - 1)]
             for b in secret]
    result: list[tuple[int, list[int]]] = []
    for x in range(1, shares + 1):
        ys = []
        for coeffs in polys:
            y, x_pow = 0, 1
            for c in coeffs:
                y = (y + c * x_pow) % _GF257
                x_pow = x_pow * x % _GF257
            ys.append(y)
        result.append((x, ys))
    return result


def shamir_recover_bytes(shares: list[tuple[int, list[int]]]) -> bytes:
    """Recover bytes split by :func:`shamir_split_bytes`."""
    if not shares:
        raise ValueError("no shares given")
    length = len(shares[0][1])
    if any(len(ys) != length for _, ys in shares):
        raise ValueError("share lengths differ")
    xs = [x for x, _ in shares]
    out = bytearray()
    for i in range(length):
        value = _lagrange_at_zero(xs, [ys[i] for _, ys in shares], _GF257)
        if value > 255:
            raise ValueError("recovered value > 255: wrong/insufficient shares")
        out.append(value)
    return bytes(out)


# ===========================================================================
# 11. FFT and NTT polynomial multiplication
# ===========================================================================
# Convolution theorem: DFT(a * b) = DFT(a) . DFT(b) pointwise, where * is
# polynomial (linear) convolution.  Cooley-Tukey splits even/odd indices:
# T(N) = 2T(N/2) + O(N)  =>  O(N log N), vs O(N^2) naive.
# FFT works over complex numbers (rounding at the end; exact only while
# coefficients stay well below 2**53 / N).  NTT is the same butterfly over
# a finite field GF(p) with a primitive N-th root of unity — exact mod p,
# no rounding.  998244353 = 119 * 2**23 + 1, primitive root 3, supports
# lengths up to 2**23.

def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fft(a: list[complex], invert: bool = False) -> list[complex]:
    """Iterative Cooley-Tukey FFT.  len(a) must be a power of two.

    ``invert=True`` computes the inverse transform (conjugate roots,
    1/N scaling), so ifft(fft(a)) == a up to float error.
    Time O(N log N), memory O(N)."""
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError("FFT length must be a power of two")
    a = list(a)
    # Bit-reversal permutation (in place).
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = 2 * math.pi / length * (1 if invert else -1)
        w_len = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1 + 0j
            half = length // 2
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= w_len
        length <<= 1
    if invert:
        a = [x / n for x in a]
    return a


def ifft(a: list[complex]) -> list[complex]:
    """Inverse FFT; see :func:`fft`."""
    return fft(a, invert=True)


def convolve_fft(a: list[int], b: list[int]) -> list[int]:
    """Exact integer convolution via FFT + rounding.

    Safe while true coefficients are << 2**53 (roughly: len * max|a| *
    max|b| < ~10**15).  For bigger values use NTT with CRT reconstruction
    or Karatsuba.  Time O(N log N), N = next pow2(len(a)+len(b)-1)."""
    if not a or not b:
        return []
    n = _next_pow2(len(a) + len(b) - 1)
    fa = fft([complex(x, 0) for x in a] + [0j] * (n - len(a)))
    fb = fft([complex(x, 0) for x in b] + [0j] * (n - len(b)))
    fc = [x * y for x, y in zip(fa, fb)]
    result = ifft(fc)
    return [int(round(x.real)) for x in result[:len(a) + len(b) - 1]]


NTT_MOD = 998244353
NTT_ROOT = 3                                # primitive root of NTT_MOD


def ntt(a: list[int], invert: bool = False, mod: int = NTT_MOD,
        root: int = NTT_ROOT) -> list[int]:
    """Number Theoretic Transform over GF(mod).  len(a) a power of two,
    at most 2**23 for the default mod.  Same butterfly as FFT with the
    complex root of unity replaced by root**((mod-1)/N).  O(N log N)."""
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError("NTT length must be a power of two")
    if (mod - 1) % n != 0:
        raise ValueError(f"mod {mod} has no primitive {n}-th root of unity")
    a = [x % mod for x in a]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w_len = pow(root, (mod - 1) // length, mod)
        if invert:
            w_len = mod_inverse(w_len, mod)
        for i in range(0, n, length):
            w = 1
            half = length // 2
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w % mod
                a[i + k] = (u + v) % mod
                a[i + k + half] = (u - v) % mod
                w = w * w_len % mod
        length <<= 1
    if invert:
        n_inv = mod_inverse(n, mod)
        a = [x * n_inv % mod for x in a]
    return a


def convolve_ntt(a: list[int], b: list[int], mod: int = NTT_MOD) -> list[int]:
    """Convolution modulo ``mod`` (default 998244353) via NTT.  Exact in
    the field — coefficients are reduced mod ``mod``.  O(N log N)."""
    if not a or not b:
        return []
    n = _next_pow2(len(a) + len(b) - 1)
    fa = ntt(list(a) + [0] * (n - len(a)), mod=mod)
    fb = ntt(list(b) + [0] * (n - len(b)), mod=mod)
    fc = [x * y % mod for x, y in zip(fa, fb)]
    return ntt(fc, invert=True, mod=mod)[:len(a) + len(b) - 1]


# ===========================================================================
# 12. Karatsuba multiplication
# ===========================================================================
# Split x = x1*B + x0, y = y1*B + y0.  Naive needs 4 half-size products;
# Karatsuba needs 3: z0=x0y0, z2=x1y1, z1=(x0+x1)(y0+y1)-z0-z2.
# T(k) = 3T(k/2) + O(k)  =>  O(k**log2(3)) ~ O(k**1.585) vs O(k**2).
# (CPython's built-in big-int multiplication already uses Karatsuba above
# a threshold, so karatsuba_int will not beat ``*`` — it demonstrates the
# recursion; karatsuba_poly genuinely beats naive polynomial multiply.)

def karatsuba_int(x: int, y: int, threshold_bits: int = 64) -> int:
    """Integer product by Karatsuba recursion (sign-aware)."""
    if x == 0 or y == 0:
        return 0
    sign = -1 if (x < 0) ^ (y < 0) else 1
    x, y = abs(x), abs(y)
    if min(x.bit_length(), y.bit_length()) <= threshold_bits:
        return sign * x * y
    half = max(x.bit_length(), y.bit_length()) // 2
    mask = (1 << half) - 1
    x0, x1 = x & mask, x >> half
    y0, y1 = y & mask, y >> half
    z0 = karatsuba_int(x0, y0, threshold_bits)
    z2 = karatsuba_int(x1, y1, threshold_bits)
    z1 = karatsuba_int(x0 + x1, y0 + y1, threshold_bits) - z0 - z2
    return sign * ((z2 << (2 * half)) + (z1 << half) + z0)


def multiply_polynomials_naive(a: list[int], b: list[int]) -> list[int]:
    """O(len(a)*len(b)) convolution — the reference oracle."""
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av:
            for j, bv in enumerate(b):
                out[i + j] += av * bv
    return out


def _poly_add(a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)
            for i in range(n)]


def _poly_sub(a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)
            for i in range(n)]


def karatsuba_poly(a: list[int], b: list[int],
                   threshold: int = 16) -> list[int]:
    """Polynomial product by Karatsuba: O(N**1.585) coefficient ops.
    Coefficients are low-degree first: [a0, a1, ...] = a0 + a1 x + ..."""
    if not a or not b:
        return []
    if min(len(a), len(b)) <= threshold:
        return multiply_polynomials_naive(a, b)
    half = max(len(a), len(b)) // 2
    a0, a1 = a[:half], a[half:]
    b0, b1 = b[:half], b[half:]
    z0 = karatsuba_poly(a0, b0, threshold)
    z2 = karatsuba_poly(a1, b1, threshold)
    z1 = _poly_sub(_poly_sub(karatsuba_poly(_poly_add(a0, a1),
                                            _poly_add(b0, b1), threshold),
                             z0), z2)
    out = [0] * (len(a) + len(b) - 1)
    for offset, part in ((0, z0), (half, z1), (2 * half, z2)):
        for i, v in enumerate(part):
            if offset + i < len(out):
                out[offset + i] += v
    return out


# ===========================================================================
# 13. Combinatorics: nCr mod prime (Lucas)
# ===========================================================================
# For prime p and n, r < p: nCr mod p from factorials + Fermat inverses,
# O(p) precompute, O(1) per query.  For huge n, Lucas' theorem writes n, r
# in base p: C(n, r) == prod C(n_i, r_i) (mod p), with C(n_i, r_i) = 0 if
# r_i > n_i.  O(p + log_p n) after the factorial table.

class _FactorialsModPrime:
    """Factorial / inverse-factorial tables modulo a prime p."""

    def __init__(self, p: int):
        if not is_prime(p):
            raise ValueError("modulus must be prime")
        self.p = p
        self.fact = [1] * p
        for i in range(1, p):
            self.fact[i] = self.fact[i - 1] * i % p
        self.inv_fact = [1] * p
        if p > 1:
            self.inv_fact[p - 1] = pow(self.fact[p - 1], p - 2, p)  # Fermat
            for i in range(p - 2, 0, -1):
                self.inv_fact[i] = self.inv_fact[i + 1] * (i + 1) % p

    def small_ncr(self, n: int, r: int) -> int:
        """C(n, r) mod p for 0 <= n < p (0 if r out of range)."""
        if r < 0 or r > n:
            return 0
        p = self.p
        return (self.fact[n] * self.inv_fact[r] % p
                * self.inv_fact[n - r] % p)


_FACTORIAL_CACHE: dict[int, _FactorialsModPrime] = {}


def _factorials(p: int) -> _FactorialsModPrime:
    if p not in _FACTORIAL_CACHE:
        _FACTORIAL_CACHE[p] = _FactorialsModPrime(p)
    return _FACTORIAL_CACHE[p]


def lucas_ncr(n: int, r: int, p: int) -> int:
    """C(n, r) mod prime p by Lucas' theorem.  Works for n up to 10**18+
    (any Python int) as long as p is small enough for an O(p) table —
    for p ~ 10**9+7 and n < p use :func:`ncr_mod_prime` instead, which
    avoids the table when n is small relative to p."""
    if r < 0 or r > n:
        return 0
    table = _factorials(p)
    result = 1
    while n or r:
        result = result * table.small_ncr(n % p, r % p) % p
        if result == 0:
            return 0
        n //= p
        r //= p
    return result


def ncr_mod_prime(n: int, r: int, p: int) -> int:
    """C(n, r) mod prime p, choosing the cheaper route:

    * n < p: direct numerator/denominator product, O(min(r, n-r)) — no
      O(p) table, so huge primes (1e9+7) are fine.
    * n >= p: Lucas' theorem (needs the O(p) factorial table, so p
      should be modest, say <= 10**7).
    """
    if r < 0 or r > n:
        return 0
    if not is_prime(p):
        raise ValueError("modulus must be prime")
    if n >= p:
        return lucas_ncr(n, r, p)
    r = min(r, n - r)
    num = den = 1
    for i in range(r):
        num = num * (n - i) % p
        den = den * (i + 1) % p
    return num * mod_inverse(den, p) % p


# ===========================================================================
# Demo
# ===========================================================================

def _demo() -> None:
    print("primes <= 50:        ", sieve_eratosthenes(50))
    print("segmented [10^12, +60]:", sieve_segmented(10**12, 10**12 + 60))
    print("is_prime(2^61-1):   ", is_prime(2**61 - 1))
    print("factorize(2^64-1):  ", factorize(2**64 - 1))
    print("crt([2,3,2],[3,5,7]):", crt([2, 3, 2], [3, 5, 7]))
    print("phi(36), mu(30), mu(12):", euler_totient(36), mobius(30), mobius(12))
    print("pi(10^6):           ", prime_pi(10**6))
    print("dlog 2^x=13 mod 101:", discrete_log(2, 13, 101))
    # 1024 bits so OAEP-SHA256 fits: max message = 128 - 2*32 - 2 = 62 bytes.
    key = rsa_generate_keypair(1024, rng=random.Random(42))
    c = rsa_encrypt_int(12345, key["e"], key["n"])
    print("RSA roundtrip:      ", rsa_decrypt_int(c, key["d"], key["n"]))
    ct = rsa_oaep_encrypt(b"hello number theory", key["e"], key["n"],
                          rng=random.Random(1))
    print("OAEP-like roundtrip:", rsa_oaep_decrypt(ct, key["d"], key["n"]))
    p, g = dh_generate_params(128, rng=random.Random(7))
    a_priv, a_pub = dh_keypair(p, g, rng=random.Random(8))
    b_priv, b_pub = dh_keypair(p, g, rng=random.Random(9))
    print("DH secrets match:   ",
          dh_shared_secret(b_pub, a_priv, p)
          == dh_shared_secret(a_pub, b_priv, p))
    shares = shamir_split_bytes(b"top secret", 3, 5, rng=random.Random(3))
    print("Shamir 3-of-5:      ", shamir_recover_bytes(shares[1:4]))
    print("FFT conv:           ", convolve_fft([1, 2, 3], [4, 5, 6]))
    print("NTT conv:           ", convolve_ntt([1, 2, 3], [4, 5, 6]))
    print("Karatsuba poly:     ", karatsuba_poly([1, 2, 3], [4, 5, 6]))
    print("C(10^18, 3) mod 7:  ", lucas_ncr(10**18, 3, 7))
    print("\nNOTE: crypto here is educational, not production.")


if __name__ == "__main__":
    _demo()
