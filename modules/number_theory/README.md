# Number Theory — Algorithms Encyclopedia (Module 7/8)

Pure Python 3 standard library, implemented from scratch. No dependencies.

> **Educational cryptography warning.** The RSA, Diffie–Hellman and Shamir
> code demonstrates the mathematics. It is **not production cryptography**:
> no side-channel (timing/cache) protection, demo parameter sizes, an
> OAEP-*like* padding rather than a vetted implementation, and no peer-value
> validation/KDF in DH. Use a maintained library (e.g. `cryptography`) with
> standard parameters for real systems.

## Files

| File | What |
|---|---|
| `number_theory.py` | The library (see contents below) + runnable demo |
| `test_number_theory.py` | Property tests vs naive/brute-force oracles, seeded |
| `bench.py` | Benchmarks vs naive baselines → `results.json` |
| `visualizer.py` | Generates `sieve_grid.svg`, `fft_butterfly.svg`, `visualizer.html` |
| `results.json` | Latest benchmark run (machine-dependent timings) |

## Run

```bash
python3 number_theory.py            # demo of every subsystem
python3 -m unittest test_number_theory -v
python3 bench.py                    # writes results.json
python3 visualizer.py               # writes the SVG/HTML visualizer
```

## Contents & complexity

`n` = numeric value, `N` = sieve bound / transform length, `k` = bit-length.

| Algorithm | Function(s) | Time | Memory |
|---|---|---|---|
| Eratosthenes (odd-only) | `sieve_eratosthenes` | O(N log log N) | O(N) bytes |
| Linear sieve (+spf/φ/μ) | `sieve_linear` | O(N) | O(N) |
| Segmented sieve | `sieve_segmented` | O((R−L) log log R + √R) | O(R−L+√R) |
| Miller–Rabin | `miller_rabin`, `is_prime` | O(k³) naive; deterministic < 2⁶⁴ (12 bases) | O(k) |
| Pollard Rho (Brent) | `pollard_rho`, `factorize` | O(n^¼) expected | O(1) |
| Extended Euclid | `gcd`, `extended_gcd`, `mod_inverse` | O(k) divisions | O(k) |
| CRT (non-coprime ok) | `crt` | O(k²) ops | O(k) |
| Fast pow / powmod | `fast_pow`, `fast_pow_mod` | O(log e) mults | O(k) |
| Totient φ | `euler_totient`, `totient_sieve` | factor / O(N log log N) | O(N) sieve |
| Möbius μ | `mobius`, `mobius_sieve` | factor / O(N) | O(N) sieve |
| Prime counting π(x) | `prime_pi` (Meissel–Lehmer) | ≈O(x^⅔/log x) | O(√x) |
| Discrete log | `discrete_log` (baby-step giant-step) | O(√p) | O(√p) |
| RSA textbook | `rsa_generate_keypair`, `rsa_encrypt_int`, `rsa_decrypt_int` | O(k³) naive | O(k) |
| RSA OAEP-like padding | `rsa_oaep_encrypt/decrypt` | RSA + SHA-256 MGF1 | O(k) |
| Diffie–Hellman | `dh_generate_params` (safe prime), `dh_keypair`, `dh_shared_secret` | O(k³) naive | O(k) |
| Shamir secret sharing | `shamir_split/recover_int`, `..._bytes` over GF(257) | O(t·shares) split, O(t²) recover | O(t) |
| FFT convolution | `fft`, `ifft`, `convolve_fft` | O(N log N) | O(N) |
| NTT convolution | `ntt`, `convolve_ntt` (mod 998244353) | O(N log N) | O(N) |
| Karatsuba | `karatsuba_int`, `karatsuba_poly` | O(N^1.585) | O(N) |
| nCr mod prime | `ncr_mod_prime`, `lucas_ncr` (Lucas) | O(min(r,n−r)) or O(p+log_p n) | O(p) table |

## Notes

- **Miller–Rabin determinism:** testing the first 12 prime bases is exact
  for n < 3.3·10²⁴, hence for all n < 2⁶⁴. Above that, `is_prime` adds
  random rounds (error < 4⁻¹⁶ by default).
- **Textbook RSA is malleable and deterministic** — the tests demonstrate
  `(2m)^e = 2^e·m^e`. That is exactly why real RSA uses randomised padding
  (OAEP/PSS). The OAEP-like code follows RFC 8017's structure with
  SHA-256/MGF1 so the shape is faithful, but it is unaudited and not
  constant-time.
- **Shamir over GF(257):** 257 is prime and > 255, so each byte is a field
  element; share y-values can be 256, so shares are int lists, not bytes.
  Any `threshold` shares recover the secret; fewer reveal nothing.
- **FFT vs NTT:** FFT rounds complex floats (exact while coefficients stay
  ≪ 2⁵³); NTT is exact modulo 998244353 = 119·2²³+1 (primitive root 3,
  lengths up to 2²³). Karatsuba needs no rounding and no modulus.
- **Lehmer π(x)** is exact (not the π(x) ≈ x/ln x approximation):
  π(10¹⁰) = 455052511 is verified in the benchmark.
