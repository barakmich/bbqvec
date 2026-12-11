package bbq

import (
	"fmt"
	"sync"
)

type Result struct {
	Similarity float32
	ID         ID
}

func (r Result) String() string {
	return fmt.Sprintf("(%d %0.4f)", r.ID, r.Similarity)
}

type ResultSet struct {
	inner sync.Mutex
	sims  []float32
	ids   []ID
	k     int
	valid int
}

func NewResultSet(topK int) *ResultSet {
	return &ResultSet{
		k:     topK,
		sims:  make([]float32, topK),
		ids:   make([]ID, topK),
		valid: 0,
	}
}

func (rs *ResultSet) Len() int {
	return len(rs.sims)
}

// ComputeRecall returns the fraction of the baseline's top-`at` IDs
// that appear in this result set's top-`at` IDs.
//
// Recall@K = |Returned ∩ True Top-K| / K
func (rs *ResultSet) ComputeRecall(baseline *ResultSet, at int) float64 {
	if at <= 0 {
		return 0
	}
	kBase := min(at, baseline.valid)
	kRet := min(at, rs.valid)
	if kBase == 0 || kRet == 0 {
		return 0
	}
	found := 0
	for _, v := range baseline.ids[:kBase] {
		for _, w := range rs.ids[:kRet] {
			if v == w {
				found += 1
			}
		}
	}
	return float64(found) / float64(kBase)
}

// ComputePrecision returns the fraction of this result set's top-`at` IDs
// that appear in the baseline (ground truth).
//
// Precision@K = |Returned ∩ GroundTruth| / K
//
// The baseline should be the ground-truth result set, typically larger than
// `at`. For example, if baseline is top-100 and at=10, precision@10 answers:
// "of my 10 results, how many are in the true top-100?"
func (rs *ResultSet) ComputePrecision(baseline *ResultSet, at int) float64 {
	if at <= 0 {
		return 0
	}
	if at > rs.valid {
		at = rs.valid
	}
	if at == 0 {
		return 0
	}
	// Build a set of ALL baseline IDs for O(1) lookup.
	// Precision checks against the full ground truth, not just top-`at`.
	baselineSet := make(map[ID]struct{}, baseline.valid)
	for _, v := range baseline.ids[:baseline.valid] {
		baselineSet[v] = struct{}{}
	}
	found := 0
	for _, w := range rs.ids[:at] {
		if _, ok := baselineSet[w]; ok {
			found += 1
		}
	}
	return float64(found) / float64(at)
}

// PrecisionRecall returns both precision and recall at the given K.
//
// The baseline should be the ground-truth result set (typically from a
// full table scan). It can be larger than `at` to test precision when
// the true neighborhood is broader than the returned K.
func (rs *ResultSet) PrecisionRecall(baseline *ResultSet, at int) (precision, recall float64) {
	return rs.ComputePrecision(baseline, at), rs.ComputeRecall(baseline, at)
}

func (rs *ResultSet) String() string {
	return fmt.Sprint(rs.ToSlice())
}

func (rs *ResultSet) AddResult(id ID, sim float32) bool {
	if rs.k <= 0 {
		return false
	}
	// Do a quick check...
	if rs.valid == rs.k {
		// Bail if the last one beats us
		last := rs.sims[len(rs.sims)-1]
		if last > sim {
			return false
		}
	}
	rs.inner.Lock()
	defer rs.inner.Unlock()
	insert := 0
	found := false
	for insert != rs.k {
		// If we're building it out, then the new insertion point is at the end.
		if rs.valid <= insert {
			rs.valid += 1
			found = true
			break
		}
		if rs.ids[insert] == id {
			return true
		}
		if rs.sims[insert] < sim {
			found = true
			break
		}
		insert++
	}
	if !found {
		return false
	}
	copy(rs.sims[insert+1:], rs.sims[insert:])
	rs.sims[insert] = sim
	copy(rs.ids[insert+1:], rs.ids[insert:])
	rs.ids[insert] = id
	return true
}

func (rs *ResultSet) ToSlice() []*Result {
	out := make([]*Result, rs.valid)
	for i := range out {
		out[i] = &Result{
			Similarity: rs.sims[i],
			ID:         rs.ids[i],
		}
	}
	return out
}
