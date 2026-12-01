"""Reproduce the fixed-10% sample-size example in Section 10."""
from math import ceil, e, isclose, log


def main():
    fraction, radius = .10, 2
    trace, top_eigenvalue = 8, 7
    contamination = top_eigenvalue * fraction**2 * log(e / (1 - 2*fraction))
    sampling_numerator = trace / (1 - 2*fraction)
    for n in (100, 200, 400):
        k = n // 10
        sampling = trace / (n - 2 * k)
        rate = min(radius**2, sampling + contamination)
        print(f"N={n}: k={k}, A={sampling:.4f}, D={contamination:.4f}, T={rate:.4f}")
    crossover = sampling_numerator / contamination
    target = .15
    first_n = 10 * ceil(sampling_numerator / (target - contamination) / 10)
    assert first_n == 160
    assert 10/(first_n - 10) + contamination > target >= 10/first_n + contamination
    assert isclose(contamination, .0856200485919947)
    reduction = 1 - (.05+contamination)/(.1+contamination)
    print(f"Equal terms at N={crossover:.2f}. Reduction from 100 to 200: {100*reduction:.2f}%.")
    print(f"First multiple of ten with T <= {target}: {first_n}")


if __name__ == "__main__":
    main()
