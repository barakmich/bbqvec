package bbq

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/barakmich/vek/vek32"
)

func assertOrthonormalBasis(t *testing.T, label string, b Basis) {
	t.Helper()
	d := len(b)
	const (
		maxNormTol    = 1e-5
		maxOffDiagTol = 1e-5
	)

	var maxNormErr, maxOffDiag float64
	for i := 0; i < d; i++ {
		if len(b[i]) != d {
			t.Fatalf("%s: vector %d has length %d, want %d", label, i, len(b[i]), d)
		}
		for k, x := range b[i] {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatalf("%s: vector %d[%d] is non-finite (%v)", label, i, k, x)
			}
		}

		norm := float64(vek32.Norm(b[i]))
		if err := math.Abs(norm - 1.0); err > maxNormErr {
			maxNormErr = err
		}

		// Verify both per-pair orthogonality and Gershgorin strict diagonal
		// dominance on the Gram matrix G = B*B^T, which guarantees full rank d
		// (exact linear independence).
		var diag, offSum float64
		for j := 0; j < d; j++ {
			dot := float64(vek32.Dot(b[i], b[j]))
			if i == j {
				diag = dot
			} else {
				a := math.Abs(dot)
				offSum += a
				if a > maxOffDiag {
					maxOffDiag = a
				}
			}
		}
		if offSum >= diag {
			t.Fatalf("%s: Gram row %d failed Gershgorin dominance: off-diagonal sum %g >= diag %g", label, i, offSum, diag)
		}
	}

	if maxNormErr > maxNormTol {
		t.Errorf("%s: max |norm - 1| = %g, want <= %g", label, maxNormErr, maxNormTol)
	}
	if maxOffDiag > maxOffDiagTol {
		t.Errorf("%s: max |dot(b_i, b_j)| = %g, want <= %g", label, maxOffDiag, maxOffDiagTol)
	}
}

func TestMakeBasisOrthonormalityAndIncoherence(t *testing.T) {
	cases := []struct {
		dim             int
		nBasis          int
		maxCoherenceCap float64 // well above E[max|dot|] ~ sqrt(2*ln(d^2)/d), far below 1.0 (aligned/duplicate)
	}{
		{dim: 16, nBasis: 8, maxCoherenceCap: 0.99},
		{dim: 64, nBasis: 10, maxCoherenceCap: 0.85},
		{dim: 128, nBasis: 10, maxCoherenceCap: 0.70},
		{dim: 256, nBasis: 8, maxCoherenceCap: 0.55},
	}

	for _, tc := range cases {
		t.Run(fmt.Sprintf("dim%d_bases%d", tc.dim, tc.nBasis), func(t *testing.T) {
			store, err := NewVectorStore(NewMemoryBackend(tc.dim), tc.nBasis)
			if err != nil {
				t.Fatalf("NewVectorStore: %v", err)
			}
			if len(store.bases) != tc.nBasis {
				t.Fatalf("len(bases) = %d, want %d", len(store.bases), tc.nBasis)
			}

			for n, b := range store.bases {
				assertOrthonormalBasis(t, fmt.Sprintf("basis[%d]", n), b)
			}

			// Verify pairs of bases are rotationally distinct (incoherent), not
			// duplicated or axis-aligned.
			var worstCoherence float64
			for a := 0; a < len(store.bases); a++ {
				for b := a + 1; b < len(store.bases); b++ {
					var pairMax float64
					for i := 0; i < tc.dim; i++ {
						for j := 0; j < tc.dim; j++ {
							if d := math.Abs(float64(vek32.Dot(store.bases[a][i], store.bases[b][j]))); d > pairMax {
								pairMax = d
							}
						}
					}
					if pairMax > worstCoherence {
						worstCoherence = pairMax
					}
				}
			}
			if worstCoherence >= tc.maxCoherenceCap {
				t.Errorf("cross-basis max coherence = %.4f, want < %.2f", worstCoherence, tc.maxCoherenceCap)
			}
		})
	}
}

func TestOrthonormalizeRecoversFromDegenerateInputs(t *testing.T) {
	const dim = 32
	rng := rand.New(rand.NewSource(7))
	basis := make(Basis, dim)
	for i := range dim {
		basis[i] = NewRandVector(dim, rng)
	}

	// Inject degenerate rows: zero vector at index 0 and mid-basis, exact
	// duplicate, anti-parallel copy, and an exact linear combination.
	basis[0] = make(Vector, dim)
	basis[2] = basis[1].Clone()
	basis[3] = basis[1].Clone()
	for k := range dim {
		basis[3][k] = -basis[3][k]
	}
	basis[5] = make(Vector, dim)
	for k := range dim {
		basis[6][k] = 2*basis[1][k] - 3*basis[4][k]
	}

	for range 2 {
		if err := orthonormalize(basis, rng); err != nil {
			t.Fatalf("orthonormalize: %v", err)
		}
	}

	assertOrthonormalBasis(t, "recovered", basis)
}

func TestOrthonormalizeNearZeroAndNearCollinear(t *testing.T) {
	const dim = 64
	rng := rand.New(rand.NewSource(11))

	// NewRandVector handles dim <= 0 without spinning and produces unit vectors for dim=1.
	if v := NewRandVector(0, rng); len(v) != 0 {
		t.Fatalf("NewRandVector(0) len = %d, want 0", len(v))
	}
	for range 100 {
		v := NewRandVector(1, rng)
		if len(v) != 1 || math.Abs(float64(vek32.Norm(v))-1.0) > 1e-6 {
			t.Fatalf("NewRandVector(1) = %v, want unit vector", v)
		}
	}

	makeOrthogonalUnit := func(ref Vector) Vector {
		u := NewRandVector(dim, rng)
		dot := vek32.Dot(u, ref)
		for k := range dim {
			u[k] -= dot * ref[k]
		}
		u.Normalize()
		return u
	}

	for _, eps := range []float32{1e-7, 5e-5, 2e-4} {
		t.Run(fmt.Sprintf("eps_%g", eps), func(t *testing.T) {
			basis := make(Basis, dim)
			for i := range dim {
				basis[i] = NewRandVector(dim, rng)
			}

			// Near-zero scaled vector at index 0 and mid-basis.
			for k := range dim {
				basis[0][k] *= eps
				basis[3][k] *= eps
			}

			// Near-collinear vector: basis[2] = basis[1] + eps * u (u ⊥ basis[1]).
			// Below minBasisNorm (1e-7, 5e-5) this triggers redraw; just above
			// (2e-4) it is retained and restored to float32 precision by pass 2.
			u := makeOrthogonalUnit(basis[1])
			basis[2] = make(Vector, dim)
			for k := range dim {
				basis[2][k] = basis[1][k] + eps*u[k]
			}

			for range mgsPasses {
				if err := orthonormalize(basis, rng); err != nil {
					t.Fatalf("orthonormalize: %v", err)
				}
			}
			assertOrthonormalBasis(t, fmt.Sprintf("eps=%g", eps), basis)
		})
	}
}

func TestMakeBasisConcurrentLogger(t *testing.T) {
	const nBasis = 16
	var lines []string
	opt := func(vs *VectorStore) error {
		vs.SetLogger(func(s string, a ...any) {
			lines = append(lines, fmt.Sprintf(s, a...))
		})
		return nil
	}
	if _, err := NewVectorStore(NewMemoryBackend(8), nBasis, opt); err != nil {
		t.Fatalf("NewVectorStore: %v", err)
	}
	if want := nBasis + 2; len(lines) != want {
		t.Fatalf("logged %d lines, want %d", len(lines), want)
	}
}
