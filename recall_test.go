package bbq

import (
	"fmt"
	"math/rand"
	"sync"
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

	if err := store.AddVectorsWithOffset(0, vecs); err != nil {
		b.Fatal(err)
	}

	// Compute ground truth via full table scan with a LARGER K than topK.
	// This ensures precision and recall are independent:
	//   Precision@K = |my top-K ∩ true top-GT_K| / K
	//   Recall@K    = |my top-K ∩ true top-K| / K
	var scannable scannableBackend
	if mb, ok := be.(*MemoryBackend); ok {
		scannable = mb
	} else {
		mb := NewMemoryBackend(dim)
		for i, v := range vecs {
			if err := mb.PutVector(ID(i), v); err != nil {
				b.Fatal(err)
			}
		}
		scannable = mb
	}
	var groundTruth []*ResultSet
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

func TestResultSetRecallAndPrecision(t *testing.T) {
	gt := NewResultSet(10)
	for i := ID(0); i < 10; i++ {
		gt.AddResult(i, float32(10-i))
	}

	// Non-positive at must return 0 without panicking.
	rs := NewResultSet(5)
	for i := ID(0); i < 5; i++ {
		rs.AddResult(i, float32(5-i))
	}
	for _, badAt := range []int{-5, -1, 0} {
		if r := rs.ComputeRecall(gt, badAt); r != 0 {
			t.Errorf("ComputeRecall(at=%d) = %v, want 0", badAt, r)
		}
		if p := rs.ComputePrecision(gt, badAt); p != 0 {
			t.Errorf("ComputePrecision(at=%d) = %v, want 0", badAt, p)
		}
	}

	// Fewer results than K: Recall@10 must divide by 10 (not rs.valid=5).
	p, r := rs.PrecisionRecall(gt, 10)
	if r != 0.5 {
		t.Errorf("5/10 results: recall@10 = %v, want 0.5", r)
	}
	if p != 1.0 {
		t.Errorf("5/10 results all in GT: precision@10 = %v, want 1.0", p)
	}

	// Single result matching true #1 must report Recall@10 = 0.1, not 1.0.
	rs1 := NewResultSet(10)
	rs1.AddResult(0, 10)
	if r := rs1.ComputeRecall(gt, 10); r != 0.1 {
		t.Errorf("1 result (true #1): recall@10 = %v, want 0.1", r)
	}

	// Single result matching true #2 must also report Recall@10 = 0.1, not 0.0.
	rs2 := NewResultSet(10)
	rs2.AddResult(1, 9)
	if r := rs2.ComputeRecall(gt, 10); r != 0.1 {
		t.Errorf("1 result (true #2): recall@10 = %v, want 0.1", r)
	}

	// Empty result set.
	empty := NewResultSet(5)
	if p, r := empty.PrecisionRecall(gt, 5); p != 0 || r != 0 {
		t.Errorf("empty result set: precision=%v recall=%v, want 0, 0", p, r)
	}

	// Smaller ground truth than at: denominator caps at baseline.valid.
	smallGT := NewResultSet(3)
	for i := ID(0); i < 3; i++ {
		smallGT.AddResult(i, float32(3-i))
	}
	if r := rs.ComputeRecall(smallGT, 10); r != 1.0 {
		t.Errorf("3-elem GT, all found: recall@10 = %v, want 1.0", r)
	}
}

func TestResultSetConcurrentAddResult(t *testing.T) {
	const topK = 10
	rs := NewResultSet(topK)
	var wg sync.WaitGroup
	for g := range 4 {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := range 200 {
				rs.AddResult(ID(g*1000+i), float32(i)/200.0)
			}
		}(g)
	}
	wg.Wait()

	hits := rs.ToSlice()
	if len(hits) != topK {
		t.Fatalf("len(hits) = %d, want %d", len(hits), topK)
	}
	for i := 1; i < len(hits); i++ {
		if hits[i-1].Similarity < hits[i].Similarity {
			t.Fatalf("hits not sorted descending at %d: %v", i, hits)
		}
	}
}

func TestResultSetAddResultOrderingAndDuplicates(t *testing.T) {
	// Regression test: inserting strictly ascending similarities into a
	// partially filled ResultSet previously failed to increment valid.
	rs := NewResultSet(5)
	for i := 0; i < 5; i++ {
		if !rs.AddResult(ID(i), float32(i)*0.1) {
			t.Fatalf("AddResult(%d) returned false", i)
		}
	}
	hits := rs.ToSlice()
	if len(hits) != 5 {
		t.Fatalf("ascending fill: len(hits) = %d, want 5 (%v)", len(hits), hits)
	}
	for i, wantID := range []ID{4, 3, 2, 1, 0} {
		if hits[i].ID != wantID {
			t.Fatalf("ascending fill: hits[%d].ID = %d, want %d (%v)", i, hits[i].ID, wantID, hits)
		}
	}

	// Continue inserting higher similarities past capacity; top-5 should evict lower ones.
	for i := 5; i < 12; i++ {
		if !rs.AddResult(ID(i), float32(i)*0.1) {
			t.Fatalf("AddResult(%d) returned false", i)
		}
	}
	hits = rs.ToSlice()
	if len(hits) != 5 {
		t.Fatalf("ascending overflow: len(hits) = %d, want 5", len(hits))
	}
	for i, wantID := range []ID{11, 10, 9, 8, 7} {
		if hits[i].ID != wantID {
			t.Fatalf("ascending overflow: hits[%d].ID = %d, want %d (%v)", i, hits[i].ID, wantID, hits)
		}
	}

	// Duplicate ID with a higher similarity must not create a second entry.
	if !rs.AddResult(ID(7), 99.0) {
		t.Fatalf("duplicate AddResult(7) returned false")
	}
	seen := make(map[ID]int)
	for _, h := range rs.ToSlice() {
		seen[h.ID]++
		if seen[h.ID] > 1 {
			t.Fatalf("duplicate ID %d in %v", h.ID, rs.ToSlice())
		}
	}

	// Negative similarities (valid for cosine similarity) and descending/mixed inserts.
	neg := NewResultSet(3)
	neg.AddResult(1, -0.5)
	neg.AddResult(2, -0.2)
	neg.AddResult(3, -0.8)
	neg.AddResult(4, -0.3)
	negHits := neg.ToSlice()
	if len(negHits) != 3 {
		t.Fatalf("negative sims: len(hits) = %d, want 3", len(negHits))
	}
	for i, wantID := range []ID{2, 4, 1} {
		if negHits[i].ID != wantID {
			t.Fatalf("negative sims: hits[%d].ID = %d, want %d (%v)", i, negHits[i].ID, wantID, negHits)
		}
	}

	// k=1 and k=0 edge cases.
	one := NewResultSet(1)
	if !one.AddResult(1, 0.2) || !one.AddResult(2, 0.9) || one.AddResult(3, 0.5) {
		t.Fatalf("k=1 unexpected return values: %v", one.ToSlice())
	}
	if len(one.ToSlice()) != 1 || one.ToSlice()[0].ID != 2 {
		t.Fatalf("k=1 hits = %v, want [(2 0.9000)]", one.ToSlice())
	}
	zero := NewResultSet(0)
	if zero.AddResult(1, 1.0) || len(zero.ToSlice()) != 0 {
		t.Fatalf("k=0 should reject all inserts")
	}
}
