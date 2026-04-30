# Progress

## Status

In Progress

## Tasks

- [x] Exploration 1: Repo overview and architecture
- [x] Exploration 2: Implementation details (backends, quantization, testing, Rust)

## Files Changed

- `exploration-2-implementation-details.md` — comprehensive implementation analysis

## Notes

- Read: backend_memory.go, backend_disk.go, backend_quantized_memory.go, quantization.go, quantization_f16.go, vector.go, backend.go
- Read: Rust lib.rs, backend.rs, backend_memory.rs, backend_disk.rs, quantization.rs, vector_store.rs, vector.rs, bitmaps.rs, counting_bitmap.rs, helpers.rs, spaces/mod.rs
- Read: All 7 Go test files + 2 Rust test files + 3 Rust benchmark files + test-recall binary
- Key finding: Go uses IEEE float16, Rust uses bfloat16 — different quantization formats across languages
