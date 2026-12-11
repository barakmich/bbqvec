package bbq

import (
	"math"
	"testing"
)

func TestFloat16Quantization(t *testing.T) {
	vecs := NewRandVectorSet(1000, *dim, nil)
	mem := NewMemoryBackend(*dim)
	quant := NewQuantizedMemoryBackend(*dim, Float16Quantization{})
	for i, v := range vecs {
		mem.PutVector(ID(i), v)
		quant.PutVector(ID(i), v)
	}
	target := NewRandVector(*dim, nil)
	memrs, err := FullTableScanSearch(mem, target, 20)
	if err != nil {
		t.Fatal(err)
	}
	qrs, err := FullTableScanSearch(quant, target, 20)
	if err != nil {
		t.Fatal(err)
	}
	recall := memrs.ComputeRecall(qrs, 10)
	t.Logf("Recall %0.4f\n", recall)
	t.Logf("\n%s\n%s", memrs, qrs)
}

func TestFloat16Backend(t *testing.T) {
	vecs := NewRandVectorSet(1000, *dim, nil)
	quant := NewQuantizedMemoryBackend(*dim, Float16Quantization{})
	store, err := NewVectorStore(quant, *nBasis, WithPrespill(2))
	if err != nil {
		t.Fatal(err)
	}
	err = store.AddVectorsWithOffset(0, vecs)
	if err != nil {
		t.Fatal(err)
	}

	target := NewRandVector(*dim, nil)
	qrs, err := FullTableScanSearch(quant, target, 20)
	if err != nil {
		t.Fatal(err)
	}
	rs, err := store.FindNearest(target, 20, 20000, 2)
	if err != nil {
		t.Fatal(err)
	}
	recall := rs.ComputeRecall(qrs, 10)
	t.Logf("Recall %0.4f\n", recall)
	t.Logf("\n%s\n%s", rs, qrs)
}

func TestFloat16MarshalUnmarshalRoundTrip(t *testing.T) {
	const dims = 16
	q := Float16Quantization{}
	v := NewRandVector(dims, nil)
	lowered, err := q.Lower(v)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, q.LowerSize(dims))
	if err := q.Marshal(buf, lowered); err != nil {
		t.Fatal(err)
	}
	got, err := q.Unmarshal(buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != dims {
		t.Fatalf("len(got) = %d, want %d", len(got), dims)
	}
	for i := range dims {
		if got[i] != lowered[i] {
			t.Fatalf("dim %d: got %v, want %v", i, got[i], lowered[i])
		}
	}

	// Verify DiskBackend with Float16Quantization preserves all dimensions on reload.
	dir := t.TempDir()
	be, err := NewDiskBackend(dir, dims, q)
	if err != nil {
		t.Fatal(err)
	}
	if err := be.PutVector(0, v); err != nil {
		t.Fatal(err)
	}
	if err := be.Close(); err != nil {
		t.Fatal(err)
	}
	be, err = NewDiskBackend(dir, dims, q)
	if err != nil {
		t.Fatal(err)
	}
	defer be.Close()
	sim, err := be.ComputeSimilarity(v, 0)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(sim)-1.0) > 1e-2 {
		t.Fatalf("self-similarity after float16 disk reload = %v, want ~1.0", sim)
	}
}
