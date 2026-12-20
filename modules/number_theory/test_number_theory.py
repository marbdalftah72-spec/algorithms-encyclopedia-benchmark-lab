"""Property tests for number_theory.py — every fast algorithm is checked
against a naive / brute-force oracle or a known value, on seeded random
inputs so failures reproduce exactly.

Run:  python3 -m unittest test_number_theory -v
  or: python3 test_number_theory.py
"""

import itertools
import math
import random
import unittest

from number_theory import (
    convolve_fft, convolve_ntt, crt, dh_generate_params, dh_keypair,
    dh_shared_secret, discrete_log, euler_totient, extended_gcd, factorize,
    factorize_dict, fast_pow, fast_pow_mod, fft, gcd, ifft, is_prime,
    is_prime_small, karatsuba_int, karatsuba_poly, lucas_ncr, miller_rabin,
    mobius, mobius_sieve, mod_inverse, multiply_polynomials_naive,
    ncr_mod_prime, ntt, prime_pi, rsa_decrypt_int, rsa_encrypt_int,
    rsa_generate_keypair, rsa_oaep_decrypt, rsa_oaep_encrypt,
    shamir_recover_bytes, shamir_recover_int, shamir_split_bytes,
    shamir_split_int, sieve_eratosthenes, sieve_linear, sieve_segmented,
    totient_sieve,
)

RNG = random.Random(20261218)


# --- naive oracles ----------------------------------------------------------

def naive_primes(n):
    return [k for k in range(2, n + 1) if is_prime_small(k)]


def naive_phi(n):
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def naive_mobius(n):
    # trial-division factorisation, deliberately independent of Pollard Rho
    count, d, m = 0, 2, n
    while d * d <= m:
        if m % d == 0:
            m //= d
            if m % d == 0:
                return 0
            count += 1
        d += 1
    if m > 1:
        count += 1
    return -1 if count % 2 else 1


def naive_convolve(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


class TestSieves(unittest.TestCase):
    def test_eratosthenes_vs_trial_division(self):
        for n in [0, 1, 2, 3, 10, 100, 1000, 5000]:
            self.assertEqual(sieve_eratosthenes(n), naive_primes(n))

    def test_linear_sieve_primes_phi_mu_spf(self):
        data = sieve_linear(2000)
        self.assertEqual(data["primes"], naive_primes(2000))
        for n in range(1, 500):
            self.assertEqual(data["phi"][n], naive_phi(n), f"phi({n})")
            self.assertEqual(data["mu"][n], naive_mobius(n), f"mu({n})")
            if n > 1:
                self.assertEqual(n % data["spf"][n], 0)
                self.assertTrue(is_prime_small(data["spf"][n]))

    def test_segmented_vs_eratosthenes_random_intervals(self):
        primes = sieve_eratosthenes(200_000)
        prime_set = set(primes)
        for _ in range(60):
            lo = RNG.randrange(0, 199_000)
            hi = lo + RNG.randrange(0, 1000)
            expected = [p for p in primes if lo <= p <= hi]
            self.assertEqual(sieve_segmented(lo, hi), expected)

    def test_segmented_far_interval(self):
        lo, hi = 10**12, 10**12 + 5000
        got = sieve_segmented(lo, hi)
        self.assertTrue(all(is_prime(p) for p in got))
        # nothing prime was missed
        self.assertEqual(got, [k for k in range(lo, hi + 1) if is_prime(k)])
        self.assertEqual(got[0], 1000000000039)

    def test_segmented_edges(self):
        self.assertEqual(sieve_segmented(0, 1), [])
        self.assertEqual(sieve_segmented(2, 2), [2])
        self.assertEqual(sieve_segmented(14, 16), [])
        self.assertEqual(sieve_segmented(90, 100), [97])


class TestPrimalityAndFactorisation(unittest.TestCase):
    def test_miller_rabin_vs_trial_division(self):
        for n in range(0, 5000):
            self.assertEqual(miller_rabin(n), is_prime_small(n), f"n={n}")

    def test_miller_rabin_known_hard_cases(self):
        # Carmichael numbers and strong pseudoprimes to small bases
        for composite in [561, 1105, 1729, 41041, 2047, 1373653,
                          25326001, 3215031751, 3825123056546413051]:
            self.assertFalse(is_prime(composite), composite)
        for prime in [2**61 - 1, 2**89 - 1, 999999937, 1000000007,
                      18446744073709551557]:       # largest prime < 2^64
            self.assertTrue(is_prime(prime), prime)

    def test_factorize_random_products(self):
        primes = sieve_eratosthenes(100_000)
        for _ in range(40):
            factors = sorted(RNG.choice(primes) for _ in range(RNG.randint(1, 5)))
            n = math.prod(factors)
            self.assertEqual(factorize(n, seed=1), factors)

    def test_factorize_large_semiprime_and_known(self):
        p, q = 999999937, 999999929                # both prime, ~10^9
        self.assertEqual(factorize(p * q, seed=2), [q, p])
        self.assertEqual(factorize(2**64 - 1),
                         [3, 5, 17, 257, 641, 65537, 6700417])
        self.assertEqual(factorize(1), [])
        self.assertEqual(factorize_dict(360), {2: 3, 3: 2, 5: 1})
        # product of returned factors always reconstructs n, all prime
        for _ in range(30):
            n = RNG.randrange(2, 10**15)
            fac = factorize(n, seed=3)
            self.assertEqual(math.prod(fac), n)
            self.assertTrue(all(is_prime(f) for f in fac))


class TestEuclidCrtPow(unittest.TestCase):
    def test_gcd_and_bezout(self):
        for _ in range(500):
            a, b = RNG.randrange(-10**12, 10**12), RNG.randrange(-10**12, 10**12)
            self.assertEqual(gcd(a, b), math.gcd(a, b))
            g, x, y = extended_gcd(a, b)
            self.assertEqual(a * x + b * y, g)
            self.assertEqual(g, math.gcd(a, b))

    def test_mod_inverse(self):
        for _ in range(300):
            m = RNG.randrange(3, 10**9)
            a = RNG.randrange(1, m)
            if math.gcd(a, m) == 1:
                self.assertEqual(a * mod_inverse(a, m) % m, 1)
            else:
                with self.assertRaises(ValueError):
                    mod_inverse(a, m)

    def test_crt_vs_brute_force(self):
        for _ in range(200):
            moduli = [RNG.randrange(2, 60) for _ in range(RNG.randint(1, 4))]
            secret = RNG.randrange(0, 100_000)
            remainders = [secret % m for m in moduli]
            x, lcm = crt(remainders, moduli)
            self.assertEqual(x, secret % lcm)
            for r, m in zip(remainders, moduli):
                self.assertEqual(x % m, r)

    def test_crt_inconsistent_raises(self):
        with self.assertRaises(ValueError):
            crt([1, 2], [4, 6])                   # 1 != 2 (mod gcd=2)
        self.assertEqual(crt([1, 3], [4, 6]), (9, 12))

    def test_fast_pow_vs_builtin(self):
        for _ in range(300):
            base = RNG.randrange(-1000, 1000)
            exp = RNG.randrange(0, 200)
            self.assertEqual(fast_pow(base, exp), base ** exp)
            mod = RNG.randrange(1, 10**9)
            self.assertEqual(fast_pow_mod(base, exp, mod), pow(base, exp, mod))
        # negative exponent via inverse
        self.assertEqual(fast_pow_mod(3, -2, 7), pow(3, -2, 7))


class TestPhiMuPi(unittest.TestCase):
    def test_totient_vs_naive_and_sieve(self):
        sieve = totient_sieve(2000)
        for n in range(1, 600):
            self.assertEqual(euler_totient(n), naive_phi(n))
            self.assertEqual(sieve[n], naive_phi(n))
        # Gauss: sum_{d|n} phi(d) == n
        for n in [1, 12, 36, 100, 720]:
            divisors = [d for d in range(1, n + 1) if n % d == 0]
            self.assertEqual(sum(euler_totient(d) for d in divisors), n)

    def test_mobius_vs_naive_and_sieve(self):
        sieve = mobius_sieve(2000)
        for n in range(1, 1000):
            self.assertEqual(mobius(n), naive_mobius(n))
            self.assertEqual(sieve[n], naive_mobius(n))
        # sum_{d|n} mu(d) == [n == 1]
        for n in [1, 6, 30, 210]:
            divisors = [d for d in range(1, n + 1) if n % d == 0]
            self.assertEqual(sum(mobius(d) for d in divisors),
                             1 if n == 1 else 0)

    def test_prime_pi_known_values(self):
        known = {0: 0, 1: 0, 2: 1, 10: 4, 100: 25, 1000: 168,
                 10**4: 1229, 10**5: 9592, 10**6: 78498,
                 10**7: 664579, 10**8: 5761455}
        for x, expected in known.items():
            self.assertEqual(prime_pi(x), expected, f"pi({x})")

    def test_prime_pi_vs_sieve_random(self):
        primes = sieve_eratosthenes(300_000)
        for _ in range(50):
            x = RNG.randrange(0, 300_000)
            self.assertEqual(prime_pi(x),
                             sum(1 for p in primes if p <= x))


class TestDiscreteLog(unittest.TestCase):
    def test_vs_brute_force_all_small(self):
        for p in [7, 11, 13, 101, 257]:
            for g in range(2, p):
                seen, v = {}, 1
                for x in range(p):
                    seen.setdefault(v, x)
                    v = v * g % p
                for h in range(p):
                    self.assertEqual(discrete_log(g, h, p), seen.get(h),
                                     f"g={g} h={h} p={p}")

    def test_large(self):
        p, g, x = 1000000007, 5, 12345678
        self.assertEqual(discrete_log(g, pow(g, x, p), p), x)


class TestCryptoEducational(unittest.TestCase):
    """Round-trip tests only — this crypto is educational, not production."""

    def test_rsa_textbook_roundtrip_and_malleability(self):
        key = rsa_generate_keypair(512, rng=random.Random(11))
        for m in [0, 1, 42, 12345, key["n"] - 1]:
            c = rsa_encrypt_int(m, key["e"], key["n"])
            self.assertEqual(rsa_decrypt_int(c, key["d"], key["n"]), m)
        # textbook RSA is deterministic + malleable (why padding exists)
        c1 = rsa_encrypt_int(100, key["e"], key["n"])
        c2 = rsa_encrypt_int(2, key["e"], key["n"])
        self.assertEqual(rsa_decrypt_int(c1 * c2 % key["n"],
                                          key["d"], key["n"]), 200)

    def test_rsa_oaep_like_roundtrip_and_randomised(self):
        key = rsa_generate_keypair(1024, rng=random.Random(12))
        msg = b"attack at dawn"
        ct1 = rsa_oaep_encrypt(msg, key["e"], key["n"], rng=random.Random(1))
        ct2 = rsa_oaep_encrypt(msg, key["e"], key["n"], rng=random.Random(2))
        self.assertNotEqual(ct1, ct2)              # random seed per message
        self.assertEqual(rsa_oaep_decrypt(ct1, key["d"], key["n"]), msg)
        self.assertEqual(rsa_oaep_decrypt(ct2, key["d"], key["n"]), msg)
        with self.assertRaises(ValueError):        # tampered ciphertext
            bad = bytearray(ct1)
            bad[-1] ^= 1
            rsa_oaep_decrypt(bytes(bad), key["d"], key["n"])
        with self.assertRaises(ValueError):        # message too long
            rsa_oaep_encrypt(b"x" * 100, key["e"], key["n"])

    def test_diffie_hellman_agreement(self):
        p, g = dh_generate_params(128, rng=random.Random(21))
        self.assertTrue(is_prime(p) and is_prime((p - 1) // 2))  # safe prime
        a_priv, a_pub = dh_keypair(p, g, rng=random.Random(22))
        b_priv, b_pub = dh_keypair(p, g, rng=random.Random(23))
        self.assertEqual(dh_shared_secret(b_pub, a_priv, p),
                         dh_shared_secret(a_pub, b_priv, p))
        self.assertEqual(dh_shared_secret(b_pub, a_priv, p),
                         pow(g, a_priv * b_priv, p))

    def test_shamir_int_all_threshold_subsets(self):
        prime = 2**61 - 1
        secret = 987654321012345678
        shares = shamir_split_int(secret, 3, 6, prime, rng=random.Random(31))
        for subset in itertools.combinations(shares, 3):
            self.assertEqual(shamir_recover_int(list(subset), prime), secret)
        for subset in itertools.combinations(shares, 5):
            self.assertEqual(shamir_recover_int(list(subset), prime), secret)

    def test_shamir_bytes_gf257(self):
        secret = bytes(range(256)) + b"\x00\xffhello"
        shares = shamir_split_bytes(secret, 4, 7, rng=random.Random(32))
        for subset in itertools.combinations(shares, 4):
            self.assertEqual(shamir_recover_bytes(list(subset)), secret)
        # y-values really can be 256 (why shares are ints, not bytes)
        self.assertTrue(all(0 <= y <= 256 for _, ys in shares for y in ys))


class TestTransformsAndKaratsuba(unittest.TestCase):
    def test_fft_ifft_roundtrip(self):
        for n in [1, 2, 8, 64, 256]:
            a = [complex(RNG.uniform(-5, 5), RNG.uniform(-5, 5))
                 for _ in range(n)]
            back = ifft(fft(a))
            for x, y in zip(a, back):
                self.assertAlmostEqual(x, y, places=9)

    def test_convolve_fft_ntt_karatsuba_vs_naive(self):
        for _ in range(40):
            a = [RNG.randrange(-50, 50) for _ in range(RNG.randint(1, 70))]
            b = [RNG.randrange(-50, 50) for _ in range(RNG.randint(1, 70))]
            expected = naive_convolve(a, b)
            self.assertEqual(convolve_fft(a, b), expected)
            self.assertEqual(karatsuba_poly(a, b, threshold=4), expected)
            self.assertEqual(multiply_polynomials_naive(a, b), expected)
            self.assertEqual(convolve_ntt(a, b),
                             [v % 998244353 for v in expected])

    def test_ntt_roundtrip(self):
        a = [RNG.randrange(998244353) for _ in range(128)]
        self.assertEqual(ntt(ntt(a), invert=True), a)

    def test_karatsuba_int_vs_builtin(self):
        for _ in range(60):
            x = RNG.getrandbits(RNG.randint(1, 4096))
            y = RNG.getrandbits(RNG.randint(1, 4096))
            if RNG.random() < 0.3:
                x = -x
            self.assertEqual(karatsuba_int(x, y, threshold_bits=32), x * y)


class TestCombinatorics(unittest.TestCase):
    def test_lucas_vs_math_comb(self):
        for p in [2, 3, 5, 7, 13, 101]:
            for n in range(0, 300):
                for r in range(0, n + 1, 7):
                    self.assertEqual(lucas_ncr(n, r, p),
                                     math.comb(n, r) % p, f"C({n},{r}) mod {p}")

    def test_ncr_mod_prime_large_prime_and_huge_n(self):
        p = 1000000007
        for n, r in [(100, 30), (10**6, 12345), (p - 1, 5)]:
            self.assertEqual(ncr_mod_prime(n, r, p), math.comb(n, r) % p)
        # Lucas: C(p, 1) == 0 mod p; C(10^18, 0) == 1; C(n, r)=0 for r>n
        self.assertEqual(lucas_ncr(7, 1, 7), 0)
        self.assertEqual(lucas_ncr(10**18, 0, 7), 1)
        self.assertEqual(ncr_mod_prime(5, 9, 7), 0)
        with self.assertRaises(ValueError):
            ncr_mod_prime(10, 3, 15)               # composite modulus


if __name__ == "__main__":
    unittest.main(verbosity=2)
