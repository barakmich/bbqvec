package bbq

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"sync"

	"github.com/RoaringBitmap/roaring"
	"github.com/barakmich/vek/vek32"
)

const defaultMaxSampling = 10000

type PrintfFunc func(string, ...any)

type VectorStore struct {
	logger        PrintfFunc
	backend       VectorBackend
	dimensions    int
	nbasis        int
	bases         []Basis
	bms           []map[int]*roaring.Bitmap
	preSpill      int
	lastSaveToken uint64
}

type VectorStoreOption func(vs *VectorStore) error

func WithPrespill(prespill int) VectorStoreOption {
	return func(vs *VectorStore) error {
		if prespill <= 0 {
			prespill = 1
		} else if prespill > vs.dimensions {
			prespill = vs.dimensions
		}
		vs.preSpill = prespill
		return nil
	}
}

func NewVectorStore(backend VectorBackend, nBasis int, opts ...VectorStoreOption) (*VectorStore, error) {
	info := backend.Info()
	v := &VectorStore{
		dimensions: info.Dimensions,
		nbasis:     nBasis,
		backend:    backend,
		bases:      make([]Basis, nBasis),
		bms:        make([]map[int]*roaring.Bitmap, nBasis),
		preSpill:   1,
	}
	for _, o := range opts {
		err := o(v)
		if err != nil {
			return nil, err
		}
	}
	if info.HasIndexData {
		err := v.loadFromBackend()
		return v, err
	}
	err := v.makeBasis()
	if err != nil {
		return nil, err
	}
	err = v.Sync()
	if err != nil {
		return nil, err
	}
	return v, nil
}

func (vs *VectorStore) Close() error {
	err := vs.Sync()
	if err != nil {
		return err
	}
	return vs.backend.Close()
}

func (vs *VectorStore) SetLogger(printf PrintfFunc) {
	vs.logger = printf
}

func (vs *VectorStore) log(s string, a ...any) {
	if vs.logger != nil {
		vs.logger(s, a...)
	}
}

func (vs *VectorStore) AddVector(id ID, v Vector) error {
	if len(v) != vs.dimensions {
		return fmt.Errorf("bbq: vector dimension %d doesn't match %d", len(v), vs.dimensions)
	}
	existed := vs.backend.Exists(id)
	if err := vs.backend.PutVector(id, v); err != nil {
		return err
	}
	if existed {
		vs.removeFromBitmaps(id)
	}
	return vs.addToBitmaps([]ID{id}, []Vector{v})
}

func (vs *VectorStore) AddVectorsWithOffset(offset ID, vecs []Vector) error {
	ids := make([]ID, len(vecs))
	for i := range vecs {
		ids[i] = offset + ID(i)
	}
	return vs.AddVectorsWithIDs(ids, vecs)
}

func (vs *VectorStore) AddVectorsWithIDs(ids []ID, vecs []Vector) error {
	if len(ids) != len(vecs) {
		return fmt.Errorf("bbq: mismatched ids (%d) and vectors (%d)", len(ids), len(vecs))
	}
	for i, v := range vecs {
		if len(v) != vs.dimensions {
			return fmt.Errorf("bbq: vector %d dimension %d doesn't match %d", i, len(v), vs.dimensions)
		}
	}
	if len(vecs) == 0 {
		return nil
	}
	for i, v := range vecs {
		id := ids[i]
		existed := vs.backend.Exists(id)
		if err := vs.backend.PutVector(id, v); err != nil {
			if i > 0 {
				_ = vs.addToBitmaps(ids[:i], vecs[:i])
			}
			return err
		}
		if existed {
			vs.removeFromBitmaps(id)
		}
	}
	return vs.addToBitmaps(ids, vecs)
}

// DeleteVector removes id from the index bitmaps and, if supported by the
// backend, clears the stored vector slot.
func (vs *VectorStore) DeleteVector(id ID) error {
	vs.removeFromBitmaps(id)
	if del, ok := vs.backend.(DeletableBackend); ok {
		return del.DeleteVector(id)
	}
	return nil
}

func (vs *VectorStore) FindNearest(vector Vector, k int, searchk int, spill int) (*ResultSet, error) {
	if len(vector) != vs.dimensions {
		return nil, fmt.Errorf("bbq: query vector dimension %d doesn't match %d", len(vector), vs.dimensions)
	}
	if k <= 0 {
		return NewResultSet(0), nil
	}
	if spill < 0 {
		spill = 0
	} else if spill >= vs.dimensions {
		spill = vs.dimensions - 1
	}
	return vs.findNearestInternal(vector, k, searchk, spill)
}

func (vs *VectorStore) findNearestInternal(vector Vector, k int, searchk int, spill int) (*ResultSet, error) {
	counts := NewCountingBitmap(vs.nbasis)
	buf := make([]float32, vs.dimensions)
	maxes := make([]int, spill+1)
	for i, basis := range vs.bases {
		spillClone := roaring.New()
		vs.findIndexesForBasis(vector, basis, buf, maxes)
		for _, m := range maxes {
			if v, ok := vs.bms[i][m]; ok && v != nil {
				spillClone.Or(v)
			}
		}
		counts.Or(spillClone)
	}
	elems := counts.TopK(searchk)
	// Rerank within the reduced set
	rs := NewResultSet(k)
	if elems == nil {
		return rs, nil
	}
	var err error

	elems.Iterate(func(x uint32) bool {
		// things that take closures should really return error, so that it can abort...
		var sim float32
		sim, err = vs.backend.ComputeSimilarity(vector, ID(x))
		if err != nil {
			return false
		}
		// On err, this will be the zero value of sum (but that's ok, we're going down)
		rs.AddResult(ID(x), sim)
		return true
	})
	return rs, err
}

func (vs *VectorStore) findIndexesForBasis(target Vector, basis Basis, buf []float32, maxes []int) {
	for x, b := range basis {
		dot := vek32.Dot(b, target)
		buf[x] = dot
	}
	for i := 0; i < len(maxes); i++ {
		big := vek32.ArgMax(buf)
		small := vek32.ArgMin(buf)
		idx := 0
		if math.Abs(float64(buf[big])) >= math.Abs(float64(buf[small])) {
			idx = big
		} else {
			idx = small
		}
		if buf[idx] > 0.0 {
			maxes[i] = idx + 1
		} else {
			maxes[i] = -(idx + 1)
		}
		buf[idx] = 0.0
	}
}

func (vs *VectorStore) Sync() error {
	be, ok := vs.backend.(IndexBackend)
	if !ok {
		return nil
	}
	var err error
	vs.lastSaveToken, err = be.SaveBases(vs.bases, vs.lastSaveToken)
	if err != nil {
		return err
	}
	for b, dimmap := range vs.bms {
		for i, v := range dimmap {
			if v == nil {
				continue
			}
			err = be.SaveBitmap(b, i, v)
			if err != nil {
				return err
			}
		}
	}
	return be.Sync()
}

const (
	// mgsPasses is the number of Modified Gram-Schmidt sweeps run per basis.
	// For numerically nonsingular inputs, a second sweep restores orthogonality
	// to the float32 rounding floor (~1e-7).
	mgsPasses = 2

	// minBasisNorm rejects zero and near-collinear residuals before float32
	// cancellation degrades 2-pass MGS orthogonality.
	minBasisNorm       = 1e-4
	maxDegenerateTries = 16
)

func (vs *VectorStore) makeBasis() error {
	vs.log("Making basis set")
	errs := make([]error, vs.nbasis)
	var wg sync.WaitGroup
	var logMu sync.Mutex // PrintfFunc has no thread-safety contract.
	for n := 0; n < vs.nbasis; n++ {
		seed := rand.Int63()
		wg.Add(1)
		go func(n int, seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			basis := make(Basis, vs.dimensions)
			for i := range vs.dimensions {
				basis[i] = NewRandVector(vs.dimensions, rng)
			}
			for range mgsPasses {
				if err := orthonormalize(basis, rng); err != nil {
					errs[n] = err
					return
				}
			}
			logMu.Lock()
			vs.log("Completed basis %d", n)
			logMu.Unlock()
			vs.bases[n] = basis
		}(n, seed)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	vs.log("Completed basis set generation")
	return nil
}

// Use Modified Gram-Schmidt (https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process)
// to turn our random vectors into an orthonormal basis. If any residual collapses
// near zero (collinear, duplicate, or zero input), that vector is redrawn from
// rng and orthogonalized against all preceding basis vectors instead of dividing
// by zero.
func orthonormalize(basis Basis, rng *rand.Rand) error {
	if len(basis) == 0 {
		return nil
	}
	dim := len(basis[0])
	buf := make([]float32, dim)

	if norm := vek32.Norm(basis[0]); !isUsableNorm(norm) {
		basis[0] = NewRandVector(dim, rng)
	} else {
		vek32.DivNumber_Inplace(basis[0], norm)
	}

	cur := basis[0]
	for i := 1; i < len(basis); i++ {
		for j := i; j < len(basis); j++ {
			dot := vek32.Dot(basis[j], cur)
			vek32.MulNumber_Into(buf, cur, dot)
			vek32.Sub_Inplace(basis[j], buf)
			norm := vek32.Norm(basis[j])
			if !isUsableNorm(norm) {
				if err := replaceDegenerate(basis, i, j, buf, rng); err != nil {
					return err
				}
				continue
			}
			vek32.DivNumber_Inplace(basis[j], norm)
		}
		cur = basis[i]
	}
	return nil
}

// replaceDegenerate draws a replacement for basis[j] that is orthogonal to
// basis[0..upto-1] and unit-length.
func replaceDegenerate(basis Basis, upto, j int, buf []float32, rng *rand.Rand) error {
	dim := len(basis[0])
	for range maxDegenerateTries {
		cand := NewRandVector(dim, rng)
		ok := true
		for range 2 {
			for k := 0; k < upto; k++ {
				dot := vek32.Dot(cand, basis[k])
				vek32.MulNumber_Into(buf, basis[k], dot)
				vek32.Sub_Inplace(cand, buf)
			}
			norm := vek32.Norm(cand)
			if !isUsableNorm(norm) {
				ok = false
				break
			}
			vek32.DivNumber_Inplace(cand, norm)
		}
		if ok {
			basis[j] = cand
			return nil
		}
	}
	return fmt.Errorf("bbq: failed to replace degenerate basis vector %d after %d attempts", j, maxDegenerateTries)
}

func isUsableNorm(norm float32) bool {
	f := float64(norm)
	return !math.IsNaN(f) && !math.IsInf(f, 0) && norm >= minBasisNorm
}

func debugPrintBasis(basis Basis) {
	for i := 0; i < len(basis); i++ {
		sim := make([]any, len(basis))
		for j := 0; j < len(basis); j++ {
			sim[j] = vek32.CosineSimilarity(basis[i], basis[j])
		}
		pattern := strings.Repeat("%+.15f  ", len(basis))
		fmt.Printf(pattern+"\n", sim...)
	}
}

func (vs *VectorStore) removeFromBitmaps(id ID) {
	for _, m := range vs.bms {
		if m == nil {
			continue
		}
		for _, bm := range m {
			if bm != nil {
				bm.Remove(uint32(id))
			}
		}
	}
}

func (vs *VectorStore) addToBitmaps(ids []ID, vectors []Vector) error {
	var wg sync.WaitGroup
	for n, basis := range vs.bases {
		wg.Add(1)
		go func(n int, basis Basis, wg *sync.WaitGroup) {
			if v := vs.bms[n]; v == nil {
				vs.bms[n] = make(map[int]*roaring.Bitmap)
			}
			buf := make([]float32, vs.dimensions)
			maxes := make([]int, vs.preSpill)
			for i := range vectors {
				id := ids[i]
				v := vectors[i]
				vs.findIndexesForBasis(v, basis, buf, maxes)
				for _, m := range maxes {
					if vs.bms[n][m] == nil {
						vs.bms[n][m] = roaring.NewBitmap()
					}
					vs.bms[n][m].Add(uint32(id))
				}
			}
			wg.Done()
		}(n, basis, &wg)
	}
	wg.Wait()
	return nil
}

func (vs *VectorStore) loadFromBackend() error {
	var err error
	be, ok := vs.backend.(IndexBackend)
	if !ok {
		panic("Backend suggested that it could store indexes, but it cannot")
	}
	vs.bases, err = be.LoadBases()
	if err != nil {
		return err
	}
	vs.nbasis = len(vs.bases)
	vs.bms = make([]map[int]*roaring.Bitmap, vs.nbasis)
	for b := 0; b < vs.nbasis; b++ {
		dimmap := make(map[int]*roaring.Bitmap)
		for i := 1; i <= vs.dimensions; i++ {
			bm, err := be.LoadBitmap(b, i)
			if err != nil {
				return err
			}
			if bm != nil {
				dimmap[i] = bm
			}
			bm, err = be.LoadBitmap(b, -i)
			if err != nil {
				return err
			}
			if bm != nil {
				dimmap[-i] = bm
			}
		}
		vs.bms[b] = dimmap
	}
	return nil
}
