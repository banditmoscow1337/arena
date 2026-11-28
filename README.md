# arena

`arena` is an off-heap, region-based `mmap` memory allocator for Go on Unix systems. It stores payloads, region metadata, free-list heads, and availability bitmaps inside a single memory mapping, keeping allocated data invisible to the Go garbage collector while supporting concurrent `Alloc`/`Free` with zero Go heap allocations on hot paths.

## Features

- **Zero-GC off-heap storage:** Payloads live in an anonymous or file-backed `mmap` region and are addressed by 8-byte-aligned `uint64` offsets.
- **Region-based reclamation:** Memory is partitioned into 2 MiB regions (`RegionSize`) with per-TLAB bump/free caches, 18 size classes, and automatic physical page release when regions empty.
- **Two operating modes:**
  - **Default (compacting hints):** Tracks low-occupancy regions via `NeedsEvacuation`, keeps a small warm pool of reusable regions, and releases physical pages automatically on recycle.
  - **`WithNonMoving()`:** Disables evacuation hints, enables large size classes up to `RegionSize` with an availability bitmap index, and defers physical page release to `Trim()`.
- **File-backed persistence (`OpenFile`):** Holds an exclusive `flock`, performs a two-phase `msync` on `Close()`, detects unclean shutdowns via a dirty flag, and supports optional freelist/index sanitization with `WithAllowRecovery()`.

## Requirements

- **OS:** Unix (`//go:build unix` — Linux, macOS, BSDs). Windows is not supported.
- **Go:** 1.24+

## Installation

```bash
go get github.com/banditmoscow1337/arena
```

## Quick Start

```go
package main

import (
	"fmt"
	"unsafe"

	"github.com/banditmoscow1337/arena"
)

func main() {
	a, err := arena.New(64 * arena.RegionSize) // 128 MiB anonymous mapping
	if err != nil {
		panic(err)
	}
	defer a.Close()

	off, err := a.Alloc(64)
	if err != nil {
		panic(err)
	}
	defer a.Free(off)

	buf := unsafe.Slice((*byte)(a.GetPtr(off)), 64)
	copy(buf, "hello arena")
	fmt.Println(string(buf[:11]))
}
```

### File-Backed Arena

```go
f, err := os.OpenFile("data.arena", os.O_RDWR|os.O_CREATE, 0o600)
if err != nil {
	panic(err)
}
const size = 32 * arena.RegionSize
if err := f.Truncate(size); err != nil {
	panic(err)
}

a, err := arena.OpenFile(f, size, arena.WithNonMoving(), arena.WithAllowRecovery())
if err != nil {
	panic(err)
}
defer a.Close()
```

### Options

- `WithNonMoving()` — disables `NeedsEvacuation` hints, enables large size-class reuse, and defers physical page reclamation to `Trim()`.
- `WithNumTLABs(n int)` — overrides the fixed TLAB pool size (defaults to `max(2*GOMAXPROCS, 128)`).
- `WithAllowRecovery()` — permits reopening a file-backed arena after an unclean shutdown by sanitizing region freelists and rebuilding availability bitmaps.

## Benchmarks

Measured on Apple M1 (`darwin/arm64`, 8 cores):

| Benchmark | Time / op | Allocs / op |
| :--- | ---: | ---: |
| `BenchmarkArena_GetPtr-8` | `0.64 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_MultiClass_Parallel-8` | `5.02 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_AllocFree_Parallel-8` | `6.23 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_MixedWorkload_Parallel-8` | `7.17 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_BumpOnly-8` | `24.51 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_AllocFree_SingleClass-8` | `25.39 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_AllocBatch-8` | `97.68 ns/op` | `0 B/op, 0 allocs/op` |
| `BenchmarkArena_LargeAlloc_Parallel-8` | `338.0 ns/op` | `0 B/op, 0 allocs/op` |

## Safety & Caveats

- **No Go pointers in payloads:** Memory inside the mapping is invisible to the Go GC. Store only pointer-free values or arena offsets.
- **Dirty reused memory:** `Alloc` may return previously freed memory; use `AllocZeroed` when zeroed bytes are required.
- **Payload concurrency & lifetime:** `Alloc` and `Free` are safe for concurrent use, but callers must synchronize access to payloads and must not dereference pointers after `Free` or `Close`.
- **Platform reclamation differences:** On Linux, empty regions punch holes in backing files via `FALLOC_FL_PUNCH_HOLE` (falling back to `MADV_DONTNEED`); on macOS, `MADV_FREE` is used.
- **File-backed performance:** File-backed arenas intentionally bypass process-local TLAB free-list caches so freed blocks remain recorded in the mapping; throughput will be lower than the anonymous-arena benchmarks above.
- **Exclusive ownership:** Concurrent mappings of the same backing file are rejected via `flock`. Callers are responsible for persisting their own root offsets.

## License

[MIT](LICENSE)
