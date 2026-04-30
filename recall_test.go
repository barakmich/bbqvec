package bbq

import (
	"fmt"
	"math/rand"
	"testing"
)

// Ground truth is computed with a larger K than the returned results so that
// precision and recall are independent metrics:
//
//   - Precision@K: of my top-K results, how many are in the true top-GT_K?
//   - Recall@K: of the true top-K, how many did I find?
//
// When GT_K == K they are identical; when GT_K > K they diverge.

const defaultGroundTruthK = 100 // ground truth top-100

// BenchmarkRecallDimensions measures recall and precision across vector dimensions.
// Tests: 10, 64, 128, 256, 512, 768, 1536 (common embedding sizes)
func BenchmarkRecallDimensions(b *testing.B) {
	dimensions := []int{10, 64, 128, 256, 512, 768, 1536}
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 1000
	spill := 4
	topK := 20

	for _, dim := range dimensions {
		b.Run(fmt.Sprintf("dim%d", dim), func(b *testing.B) {
			benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, searchK, spill, topK, NoQuantization{})
		})
	}
}

// BenchmarkRecallQuantization measures recall and precision across quantization methods.
func BenchmarkRecallQuantization(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 1000
	spill := 4
	topK := 20

	b.Run("none", func(b *testing.B) {
		benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, searchK, spill, topK, NoQuantization{})
	})
	b.Run("f16", func(b *testing.B) {
		benchPrecisionRecallF16(b, dim, nVectors, nTest, nBasis, searchK, spill, topK)
	})
}

// BenchmarkRecallSearchK measures how recall and precision degrade as searchK decreases.
func BenchmarkRecallSearchK(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	spill := 4
	topK := 20
	searchKs := []int{50, 100, 200, 500, 1000, 2000, 5000, 10000}

	for _, sk := range searchKs {
		b.Run(fmt.Sprintf("searchK%d", sk), func(b *testing.B) {
			benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, sk, spill, topK, NoQuantization{})
		})
	}
}

// BenchmarkRecallSpill measures how recall and precision change with spill factor.
func BenchmarkRecallSpill(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 1000
	topK := 20
	spills := []int{1, 2, 4, 8, 16, 32}

	for _, sp := range spills {
		b.Run(fmt.Sprintf("spill%d", sp), func(b *testing.B) {
			benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, searchK, sp, topK, NoQuantization{})
		})
	}
}

// BenchmarkRecallBasisSets measures how recall and precision scale with number of basis sets.
func BenchmarkRecallBasisSets(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	searchK := 1000
	spill := 4
	topK := 20
	basisSets := []int{5, 10, 15, 20, 30, 50}

	for _, nb := range basisSets {
		b.Run(fmt.Sprintf("basis%d", nb), func(b *testing.B) {
			benchPrecisionRecall(b, dim, nVectors, nTest, nb, searchK, spill, topK, NoQuantization{})
		})
	}
}

// BenchmarkRecallTopK measures recall and precision at different K values.
// Ground truth is top-100, returned K varies.
func BenchmarkRecallTopK(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 2000
	spill := 4
	topKs := []int{1, 5, 10, 20, 50}

	for _, k := range topKs {
		b.Run(fmt.Sprintf("topK%d", k), func(b *testing.B) {
			benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, searchK, spill, k, NoQuantization{})
		})
	}
}

// BenchmarkRecallDatasetSize measures how recall changes with dataset size.
func BenchmarkRecallDatasetSize(b *testing.B) {
	dim := 256
	nTest := 500
	nBasis := 20
	searchK := 1000
	spill := 4
	topK := 20
	sizes := []int{1_000, 10_000, 50_000, 100_000, 500_000}

	for _, size := range sizes {
		b.Run(fmt.Sprintf("vecs%d", size), func(b *testing.B) {
			benchPrecisionRecall(b, dim, size, nTest, nBasis, searchK, spill, topK, NoQuantization{})
		})
	}
}

// BenchmarkRecallDiskBackend measures recall for disk vs memory backend.
func BenchmarkRecallDiskBackend(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 1000
	spill := 4
	topK := 20

	// Memory backend
	b.Run("memory", func(b *testing.B) {
		benchPrecisionRecall(b, dim, nVectors, nTest, nBasis, searchK, spill, topK, NoQuantization{})
	})

	// Disk backend
	b.Run("disk", func(b *testing.B) {
		dir := b.TempDir()
		be, err := NewDiskBackend(dir, dim, NoQuantization{})
		if err != nil {
			b.Fatal(err)
		}
		defer be.Close()

		benchPrecisionRecallWithBackend(b, be, dim, nVectors, nTest, nBasis, searchK, spill, topK)
	})
}

// BenchmarkRecallQuantizedDiskBackend measures recall for quantized disk backend.
func BenchmarkRecallQuantizedDiskBackend(b *testing.B) {
	dim := 256
	nVectors := 50_000
	nTest := 500
	nBasis := 20
	searchK := 1000
	spill := 4
	topK := 20

	b.Run("disk_f16", func(b *testing.B) {
		dir := b.TempDir()
		be, err := NewDiskBackend(dir, dim, Float16Quantization{})
		if err != nil {
			b.Fatal(err)
		}
		defer be.Close()

		benchPrecisionRecallWithBackend(b, be, dim, nVectors, nTest, nBasis, searchK, spill, topK)
	})
}

// --- Helpers ---

func benchPrecisionRecall(b *testing.B, dim, nVectors, nTest, nBasis, searchK, spill, topK int, _ Quantization[Vector]) {
	be := NewMemoryBackend(dim)
	benchPrecisionRecallWithBackend(b, be, dim, nVectors, nTest, nBasis, searchK, spill, topK)
}

func benchPrecisionRecallF16(b *testing.B, dim, nVectors, nTest, nBasis, searchK, spill, topK int) {
	be := NewQuantizedMemoryBackend(dim, Float16Quantization{})
	benchPrecisionRecallWithBackend(b, be, dim, nVectors, nTest, nBasis, searchK, spill, topK)
}

func benchPrecisionRecallWithBackend(b *testing.B, be VectorBackend, dim, nVectors, nTest, nBasis, searchK, spill, topK int) {
	gtK := defaultGroundTruthK
	if gtK < topK {
		gtK = topK * 5
	}

	rng := rand.New(rand.NewSource(42))
	vecs := NewRandVectorSet(nVectors, dim, rng)
	testVecs := NewRandVectorSet(nTest, dim, rng)

	store, err := NewVectorStore(be, nBasis)
	if err != nil {
		b.Fatal(err)
	}

	store.AddVectorsWithOffset(0, vecs)

	// Compute ground truth via full table scan with a LARGER K than topK.
	// This ensures precision and recall are independent:
	//   Precision@K = |my top-K ∩ true top-GT_K| / K
	//   Recall@K    = |my top-K ∩ true top-K| / K
	var groundTruth []*ResultSet
	scannable, ok := be.(scannableBackend)
	if !ok {
		b.Fatal("backend not scannable")
	}
	for _, v := range testVecs {
		gt, err := FullTableScanSearch(scannable, v, gtK)
		if err != nil {
			b.Fatal(err)
		}
		groundTruth = append(groundTruth, gt)
	}

	// Run approximate search and measure precision/recall
	b.ResetTimer()
	recalls := make([]float64, 4)    // recall@1, @5, @10, @20
	precisions := make([]float64, 4) // precision@1, @5, @10, @20
	ats := []int{1, 5, 10, 20}

	for i := 0; i < b.N; i++ {
		idx := i % nTest
		v := testVecs[idx]
		gt := groundTruth[idx]

		result, err := store.FindNearest(v, topK, searchK, spill)
		if err != nil {
			b.Fatal(err)
		}

		for j, at := range ats {
			if at <= topK {
				p, r := result.PrecisionRecall(gt, at)
				precisions[j] += p
				recalls[j] += r
			}
		}
	}

	for i, at := range ats {
		if at <= topK {
			b.ReportMetric(recalls[i]/float64(b.N), fmt.Sprintf("recall@%02d", at))
			b.ReportMetric(precisions[i]/float64(b.N), fmt.Sprintf("precision@%02d", at))
		}
	}
}
