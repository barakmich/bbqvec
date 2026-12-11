package bbq

import (
	"testing"
)

func TestBasic(t *testing.T) {
	const (
		dim     = 64
		nBasis  = 10
		nVecs   = 1000
		k       = 20
		searchk = 200
	)

	vecs := NewRandVectorSet(nVecs, dim, nil)

	be := NewMemoryBackend(dim)
	store, err := NewVectorStore(be, nBasis, WithPrespill(2))
	if err != nil {
		t.Fatal(err)
	}
	if err := store.AddVectorsWithOffset(0, vecs); err != nil {
		t.Fatal(err)
	}

	store.SetLogger(t.Logf)

	// Exact stored vector must be recovered as top hit.
	selfNearest, err := store.FindNearest(vecs[0], k, searchk, 4)
	if err != nil {
		t.Fatal(err)
	}
	if hits := selfNearest.ToSlice(); len(hits) == 0 || hits[0].ID != 0 {
		t.Fatalf("self-query top hit = %v, want ID 0", hits)
	}

	target := NewRandVector(dim, nil)
	indexNearest, err := store.FindNearest(target, k, searchk, 4)
	if err != nil {
		t.Fatal(err)
	}
	ftsNearest, err := FullTableScanSearch(be, target, k)
	if err != nil {
		t.Fatal(err)
	}
	recall := indexNearest.ComputeRecall(ftsNearest, k)
	if recall <= 0 {
		t.Fatalf("expected positive recall against full scan, got %v", recall)
	}
}
