package bbq

import (
	"testing"
)

func TestDiskBackend(t *testing.T) {
	testDiskBackendQuantization(t, NoQuantization{})
}

func TestDiskBackendF16(t *testing.T) {
	testDiskBackendQuantization(t, Float16Quantization{})
}

func testDiskBackendQuantization[L any](t *testing.T, q Quantization[L]) {
	vecs := NewRandVectorSet(*nVectors, *dim, nil)

	mem := NewMemoryBackend(*dim)

	dir := t.TempDir()
	t.Log("TempDir:", dir)
	be, err := NewDiskBackend(dir, *dim, q)
	if err != nil {
		t.Fatal(err)
	}
	store, err := NewVectorStore(be, *nBasis)
	if err != nil {
		t.Fatal(err)
	}

	for i, v := range vecs {
		err := mem.PutVector(ID(i), v)
		if err != nil {
			t.Fatal("error mem put", err)
		}
		err = store.AddVector(ID(i), v)
		if err != nil {
			t.Fatal("error store put", err)
		}
		if i%10000 == 0 {
			t.Log("Wrote", i)
		}
	}
	err = store.Sync()
	if err != nil {
		t.Fatal(err)
	}

	err = store.Close()
	if err != nil {
		t.Fatal(err)
	}

	t.Log("Reopening")
	// Reopen

	be, err = NewDiskBackend(dir, *dim, q)
	if err != nil {
		t.Fatal("Couldn't open disk backend", err)
	}
	store, err = NewVectorStore(be, *nBasis)
	if err != nil {
		t.Fatal("Couldn't open vector store", err)
	}

	targetvecs := NewRandVectorSet(*testvecs, *dim, nil)
	for _, v := range targetvecs {
		fts, err := FullTableScanSearch(mem, v, 20)
		fts.Len()
		if err != nil {
			t.Fatal(err)
		}
	}

}

func TestDiskBackendReopenAndSearch(t *testing.T) {
	const (
		dims   = 16
		bases  = 6
		nVecs  = 50
		search = 50
	)
	vecs := NewRandVectorSet(nVecs, dims, nil)
	dir := t.TempDir()

	be, err := NewDiskBackend(dir, dims, NoQuantization{})
	if err != nil {
		t.Fatal(err)
	}
	store, err := NewVectorStore(be, bases)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range vecs {
		if err := store.AddVector(ID(i), v); err != nil {
			t.Fatal(err)
		}
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	// Reopening with mismatched dimensions must fail.
	if _, err := NewDiskBackend(dir, dims+1, NoQuantization{}); err == nil {
		t.Fatal("expected dimension mismatch error on reopen")
	}

	// Reopening with 0 adopts the persisted dimensions.
	be, err = NewDiskBackend(dir, 0, NoQuantization{})
	if err != nil {
		t.Fatal(err)
	}
	store, err = NewVectorStore(be, bases)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	for targetID := range 10 {
		rs, err := store.FindNearest(vecs[targetID], 5, search, 4)
		if err != nil {
			t.Fatalf("FindNearest(%d): %v", targetID, err)
		}
		hits := rs.ToSlice()
		if len(hits) == 0 {
			t.Fatalf("FindNearest(%d) returned 0 hits after reopen", targetID)
		}
		if hits[0].ID != ID(targetID) {
			t.Errorf("FindNearest(%d) top hit = %v, want ID %d", targetID, hits[0], targetID)
		}
	}
}

func TestDeleteVectorMemory(t *testing.T) {
	const dims = 16
	vecs := NewRandVectorSet(10, dims, nil)
	be := NewMemoryBackend(dims)
	store, err := NewVectorStore(be, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range vecs {
		if err := store.AddVector(ID(i), v); err != nil {
			t.Fatal(err)
		}
	}

	if err := store.DeleteVector(ID(3)); err != nil {
		t.Fatal(err)
	}
	if be.Exists(ID(3)) {
		t.Fatal("deleted ID still Exists on MemoryBackend")
	}
	rs, err := store.FindNearest(vecs[3], 10, 10, 4)
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range rs.ToSlice() {
		if h.ID == ID(3) {
			t.Fatalf("deleted ID 3 still returned by FindNearest: %v", rs)
		}
	}

	// Reusing the freed slot indexes the new vector cleanly.
	replacement := NewRandVector(dims, nil)
	if err := store.AddVector(ID(3), replacement); err != nil {
		t.Fatal(err)
	}
	rs, err = store.FindNearest(replacement, 5, 10, 4)
	if err != nil {
		t.Fatal(err)
	}
	if hits := rs.ToSlice(); len(hits) == 0 || hits[0].ID != ID(3) {
		t.Fatalf("reused ID 3 not top hit: %v", hits)
	}
}

func TestDeleteVectorDiskAndReopen(t *testing.T) {
	const dims = 16
	vecs := NewRandVectorSet(12, dims, nil)
	dir := t.TempDir()

	be, err := NewDiskBackend(dir, dims, NoQuantization{})
	if err != nil {
		t.Fatal(err)
	}
	store, err := NewVectorStore(be, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range vecs {
		if err := store.AddVector(ID(i), v); err != nil {
			t.Fatal(err)
		}
	}
	if err := store.DeleteVector(ID(5)); err != nil {
		t.Fatal(err)
	}
	if be.Exists(ID(5)) {
		t.Fatal("deleted ID still Exists on DiskBackend")
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	be, err = NewDiskBackend(dir, dims, NoQuantization{})
	if err != nil {
		t.Fatal(err)
	}
	store, err = NewVectorStore(be, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	if be.Exists(ID(5)) {
		t.Fatal("deleted ID reappeared after reopen")
	}
	rs, err := store.FindNearest(vecs[5], 12, 20, 4)
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range rs.ToSlice() {
		if h.ID == ID(5) {
			t.Fatalf("deleted ID 5 returned after reopen: %v", rs)
		}
	}

	// Remaining vector is still retrievable.
	rs, err = store.FindNearest(vecs[2], 5, 20, 4)
	if err != nil {
		t.Fatal(err)
	}
	if hits := rs.ToSlice(); len(hits) == 0 || hits[0].ID != ID(2) {
		t.Fatalf("surviving ID 2 not top hit after reopen: %v", hits)
	}
}

func TestInputValidationAndEdgeCases(t *testing.T) {
	const dims = 8
	be, err := NewDiskBackend(t.TempDir(), dims, NoQuantization{})
	if err != nil {
		t.Fatal(err)
	}
	store, err := NewVectorStore(be, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	// Empty store search returns zero hits without panicking.
	rs, err := store.FindNearest(NewRandVector(dims, nil), 5, 10, 2)
	if err != nil || len(rs.ToSlice()) != 0 {
		t.Fatalf("empty search = %v, %v; want 0 hits, nil", rs, err)
	}

	// k=0 returns zero hits without panicking.
	v := NewRandVector(dims, nil)
	if err := store.AddVector(0, v); err != nil {
		t.Fatal(err)
	}
	rs, err = store.FindNearest(v, 0, 10, 2)
	if err != nil || len(rs.ToSlice()) != 0 {
		t.Fatalf("k=0 search = %v, %v; want 0 hits, nil", rs, err)
	}

	// Wrong-dimension PutVector, AddVectorsWithIDs, and FindNearest fail cleanly.
	wrong := NewRandVector(dims+2, nil)
	if err := store.AddVector(1, wrong); err == nil {
		t.Fatal("expected dimension error on AddVector")
	}
	if err := store.AddVectorsWithIDs([]ID{1}, []Vector{wrong}); err == nil {
		t.Fatal("expected dimension error on AddVectorsWithIDs")
	}
	if err := store.AddVectorsWithIDs([]ID{1, 2}, []Vector{v}); err == nil {
		t.Fatal("expected length mismatch error on AddVectorsWithIDs")
	}
	if _, err := store.FindNearest(wrong, 5, 10, 2); err == nil {
		t.Fatal("expected dimension error on FindNearest")
	}
}
