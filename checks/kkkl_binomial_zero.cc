// Verify an integer Laurent polynomial sum after exact Kronecker substitution.
// The Python caller supplies certified disjoint exponent slots and a digit bound.
#include <gmpxx.h>
#include <iostream>
#include <vector>
int main() {
    std::size_t count;
    while (std::cin >> count) {
        mpz_class total = 0, term, shifted;
        for (std::size_t i = 0; i < count; ++i) {
            long coeff;
            unsigned long offset, n;
            if (!(std::cin >> coeff >> offset >> n)) return 2;
            term = coeff;
            for (unsigned long j = 0; j < n; ++j) {
                unsigned long stride;
                if (!(std::cin >> stride)) return 2;
                mpz_mul_2exp(shifted.get_mpz_t(), term.get_mpz_t(), stride);
                term -= shifted;
            }
            mpz_mul_2exp(shifted.get_mpz_t(), term.get_mpz_t(), offset);
            total += shifted;
        }
        if (total != 0) return 1;
        std::cout << count << " terms, numerator zero" << std::endl;
    }
}
