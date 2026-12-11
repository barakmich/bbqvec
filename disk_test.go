package bbq

import (
	"errors"
	"math"
	"testing"
)

func TestDiskBackendReopenAndSearch(t *testing.T) {
	t.Run("none", func(t *testing.T) {
		testDiskBackendReopenAndSearch(t, NoQuantization{}, Float16Quantization{})
	})
	t.Run("f16", func(t *testing.T) {
		testDiskBackendReopenAndSearch(t, Float16Quantization{}, NoQuantization{})
	})
}

func testDiskBackendReopenAndSearch[L, Other any](t *testing.T, q Quantization[L], wrongQ Quantization[Other]) {
	t.Helper()
	const (
		dims   = 16
		bases  = 6
		nVecs  = 50
		search = 50
	)
	vecs := NewRandVectorSet(nVecs, dims, nil)
	dir := t.TempDir()

	be, err := NewDiskBackend(dir, dims, q)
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

	// Reopening with mismatched dimensions or quantization must fail.
	if _, err := NewDiskBackend(dir, dims+1, q); err == nil {
		t.Fatal("expected dimension mismatch error on reopen")
	}
	if _, err := NewDiskBackend(dir, dims, wrongQ); err == nil {
		t.Fatal("expected quantization mismatch error on reopen")
	}

	// Reopening with 0 adopts the persisted dimensions.
	be, err = NewDiskBackend(dir, 0, q)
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
	if _, err := be.GetVector(ID(5)); !errors.Is(err, ErrIDNotFound) {
		t.Fatalf("GetVector(deleted) err = %v, want ErrIDNotFound", err)
	}
	if _, err := be.ComputeSimilarity(vecs[5], ID(5)); !errors.Is(err, ErrIDNotFound) {
		t.Fatalf("ComputeSimilarity(deleted) err = %v, want ErrIDNotFound", err)
	}
	// Overflowing uint64 IDs must not panic on negative int conversion.
	if err := be.DeleteVector(ID(math.MaxUint64)); err != nil {
		t.Fatalf("DeleteVector(MaxUint64) = %v, want nil", err)
	}
	if _, err := be.GetVector(ID(math.MaxUint64)); !errors.Is(err, ErrIDNotFound) {
		t.Fatalf("GetVector(MaxUint64) err = %v, want ErrIDNotFound", err)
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

type failOnIDBackend struct {
	*MemoryBackend
	failID ID
}

func (f *failOnIDBackend) PutVector(id ID, v Vector) error {
	if id == f.failID {
		return errors.New("injected PutVector failure")
	}
	return f.MemoryBackend.PutVector(id, v)
}

func TestAddVectorConsistencyOnFailure(t *testing.T) {
	const dims = 8
	vecs := NewRandVectorSet(4, dims, nil)
	bad := NewRandVector(dims+2, nil)

	// Mid-batch dimension error must not mutate backend or strip existing bitmaps.
	be := NewMemoryBackend(dims)
	store, err := NewVectorStore(be, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.AddVectorsWithOffset(0, vecs); err != nil {
		t.Fatal(err)
	}
	if err := store.AddVector(0, bad); err == nil {
		t.Fatal("expected dimension error on AddVector overwrite")
	}
	if err := store.AddVectorsWithIDs([]ID{0, 1, 2, 3}, []Vector{vecs[0], vecs[1], bad, vecs[3]}); err == nil {
		t.Fatal("expected dimension error on AddVectorsWithIDs")
	}
	if err := store.AddVectorsWithOffset(0, []Vector{vecs[0], bad}); err == nil {
		t.Fatal("expected dimension error on AddVectorsWithOffset")
	}
	for i := range vecs {
		rs, err := store.FindNearest(vecs[i], 4, 10, 4)
		if err != nil {
			t.Fatalf("FindNearest(%d): %v", i, err)
		}
		if hits := rs.ToSlice(); len(hits) == 0 || hits[0].ID != ID(i) {
			t.Fatalf("id %d lost from index after failed batch: hits=%v", i, hits)
		}
	}

	// Mid-batch backend I/O error: written prefix stays indexed, failing ID stays intact.
	mem := NewMemoryBackend(dims)
	fb := &failOnIDBackend{MemoryBackend: mem, failID: 2}
	ioStore, err := NewVectorStore(fb, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := mem.PutVector(2, vecs[2]); err != nil {
		t.Fatal(err)
	}
	if err := ioStore.addToBitmaps([]ID{2}, []Vector{vecs[2]}); err != nil {
		t.Fatal(err)
	}
	replacement := NewRandVector(dims, nil)
	err = ioStore.AddVectorsWithIDs([]ID{0, 1, 2, 3}, []Vector{vecs[0], vecs[1], replacement, vecs[3]})
	if err == nil {
		t.Fatal("expected injected PutVector error")
	}
	for _, id := range []ID{0, 1, 2} {
		rs, err := ioStore.FindNearest(vecs[id], 4, 10, 4)
		if err != nil {
			t.Fatalf("FindNearest(%d): %v", id, err)
		}
		if hits := rs.ToSlice(); len(hits) == 0 || hits[0].ID != id {
			t.Fatalf("id %d not top hit after partial I/O failure: hits=%v", id, hits)
		}
	}
	if mem.Exists(3) {
		t.Fatal("id 3 should not have been written past failing id 2")
	}
}
