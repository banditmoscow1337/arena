//go:build unix

package arena

import (
	"errors"
	"sync/atomic"
	"testing"
	"unsafe"
)

const testMaxArenaSize = 1<<32 - 1

func mustAlloc(tb testing.TB, a *Arena, size uint64) uint64 {
	tb.Helper()
	off, err := a.Alloc(size)
	if err != nil {
		tb.Fatalf("Alloc(%d) failed: %v", size, err)
	}
	return off
}

func mustAllocZeroed(tb testing.TB, a *Arena, size uint64) uint64 {
	tb.Helper()
	off, err := a.AllocZeroed(size)
	if err != nil {
		tb.Fatalf("AllocZeroed(%d) failed: %v", size, err)
	}
	return off
}

func mustAllocDense(tb testing.TB, a *Arena, size uint64) uint64 {
	tb.Helper()
	off, err := a.AllocDense(size)
	if err != nil {
		tb.Fatalf("AllocDense(%d) failed: %v", size, err)
	}
	return off
}

func mustAllocBatch(tb testing.TB, a *Arena, size uint64, count int32) uint64 {
	tb.Helper()
	off, err := a.AllocBatch(size, count)
	if err != nil {
		tb.Fatalf("AllocBatch(%d, %d) failed: %v", size, count, err)
	}
	return off
}

func mustAllocChunk(tb testing.TB, a *Arena, size uint64, count int32) uint64 {
	tb.Helper()
	off, err := a.AllocChunk(size, count)
	if err != nil {
		tb.Fatalf("AllocChunk(%d, %d) failed: %v", size, count, err)
	}
	return off
}

func mustBlockSize(tb testing.TB, size uint64) uint64 {
	tb.Helper()
	n, err := blockSize(size)
	if err != nil {
		tb.Fatalf("blockSize(%d) failed: %v", size, err)
	}
	return n
}

func reviewArena(t *testing.T) *Arena {
	t.Helper()
	a, err := New(16 * 1024 * 1024)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Close() })
	return a
}

// TestArena_BasicAllocAndFree validates fundamental mapping behavior, bounds checks,
// and pointer arithmetic.
func TestArena_BasicAllocAndFree(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	if arena.BasePtr() == nil {
		t.Fatal("expected non-nil base pointer")
	}

	// Test allocation
	off1 := mustAlloc(t, arena, 64)
	if off1 == 0 {
		t.Fatal("expected non-zero offset")
	}

	ptr1 := arena.GetPtr(off1)
	if ptr1 == nil {
		t.Fatal("expected non-nil pointer from valid offset")
	}

	// Verify reverse pointer resolution
	if arena.GetOffset(ptr1) != off1 {
		t.Fatalf("offset mismatch: expected %d, got %d", off1, arena.GetOffset(ptr1))
	}

	// Null checks
	if arena.GetPtr(0) != nil {
		t.Fatal("GetPtr(0) should return nil")
	}
	if arena.GetOffset(nil) != 0 {
		t.Fatal("GetOffset(nil) should return 0")
	}

	arena.Free(off1)
}

// TestArena_GetSizeClass ensures allocations are strictly rounded to internal slabs.
func TestArena_getSizeClass(t *testing.T) {
	tests := []struct {
		size        uint64
		expectedIdx int
		expectedSz  uint64
	}{
		{0, 0, 64},
		{32, 0, 64},
		{64, 0, 64},
		{65, 1, 128},
		{200, 2, 272},
		{500, 3, 512},
		{1000, 4, 1088},
		{1500, 5, 1600},
		{2000, 6, 2176},
		{4000, 7, 4224},
		{8000, 8, 8192},
		{8500, -1, 8500},
	}

	for _, tc := range tests {
		idx, sz := getSizeClass(tc.size)
		if idx != tc.expectedIdx || sz != tc.expectedSz {
			t.Errorf("getSizeClass(%d) = (%d, %d), expected (%d, %d)",
				tc.size, idx, sz, tc.expectedIdx, tc.expectedSz)
		}
	}
}

// TestArena_HeadLock verifies that sharded Go-side head locks keep pure 64-bit offsets
// in mapped memory without stealing low lock bits.
func TestArena_HeadLock(t *testing.T) {
	a, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	mu := a.headLock(0, 0)
	mu.Lock()
	atomic.StoreUint64(&a.regions[0].freeHeads[0], 1<<32+1024)
	if got := atomic.LoadUint64(&a.regions[0].freeHeads[0]); got != 1<<32+1024 || got&1 != 0 {
		mu.Unlock()
		t.Fatalf("unexpected head value while locked: %#x", got)
	}
	atomic.StoreUint64(&a.regions[0].freeHeads[0], 0)
	mu.Unlock()
}

// TestArena_FreeListReuse ensures that objects freed into size-class lists are correctly
// popped back out without bumping the global allocation offset.
func TestArena_FreeListReuse(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	// Sentinel allocation: keeps activeCount > 0, preventing purgeRegion
	// from destroying the free list when the batch is freed.
	_ = mustAlloc(t, arena, 8)

	var offsets []uint64
	for i := 0; i < 10; i++ {
		offsets = append(offsets, mustAlloc(t, arena, 64)) // Note: actually fits class 1 (128 bytes) due to 16-byte header
	}

	bumpOff := atomic.LoadUint64(&arena.meta.bumpOffset)

	for _, off := range offsets {
		arena.Free(off)
	}

	var reOffsets []uint64
	for i := 0; i < 10; i++ {
		reOffsets = append(reOffsets, mustAlloc(t, arena, 64))
	}

	if atomic.LoadUint64(&arena.meta.bumpOffset) != bumpOff {
		t.Fatal("bump offset moved; arena failed to reuse size class lists")
	}

	// Verify we got the exact same offsets back
	offMap := make(map[uint64]bool)
	for _, off := range offsets {
		offMap[off] = true
	}
	for _, off := range reOffsets {
		if !offMap[off] {
			t.Fatalf("reallocated offset %d was not in the original freed set", off)
		}
	}
}

// TestArena_ZeroSize validates fast paths for zero-size allocations.
func TestArena_ZeroSize(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	if off, err := arena.Alloc(0); err != nil || off != 0 {
		t.Fatalf("Alloc(0) returned (%d, %v), expected (0, nil)", off, err)
	}

	// Free(0) should safely return without panicking or altering state
	arena.Free(0)
}

// TestArena_AllocBatch ensures batch allocations correctly bump counts and offsets.
func TestArena_AllocBatch(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	batchSize := uint64(64)
	count := int32(10)
	off := mustAllocBatch(t, arena, batchSize, count)

	hdr := (*blockHeader)(arena.GetPtr(off - HeaderSize))
	expectedSize := ((batchSize + 7) &^ 7) + HeaderSize
	if hdr.Size != expectedSize {
		t.Errorf("expected batch header size %d, got %d", expectedSize, hdr.Size)
	}

	regionIdx := off / RegionSize
	active := arena.regions[regionIdx].active()
	if active != count {
		t.Errorf("expected active count %d, got %d", count, active)
	}
}

func TestAllocBatchZeroSize(t *testing.T) {
	a, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	if off, err := a.AllocBatch(0, 1); err != nil || off != 0 {
		t.Fatalf("AllocBatch(0, 1) = (%d, %v), want (0, nil)", off, err)
	}
	if off, err := a.AllocBatch(0, 0); err != nil || off != 0 {
		t.Fatalf("AllocBatch(0, 0) = (%d, %v), want (0, nil)", off, err)
	}
}

// TestArena_OOMError verifies oversized and OOM allocations return typed errors instead of panicking.
func TestArena_OOMError(t *testing.T) {
	a, err := New(RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	if _, err := a.Alloc(RegionSize + 1024); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Alloc(RegionSize+1024) err = %v, want ErrInvalidSize", err)
	}
	if _, err := a.Alloc(RegionSize - HeaderSize); !errors.Is(err, ErrOutOfMemory) {
		t.Fatalf("Alloc(RegionSize-HeaderSize) on 1-region arena err = %v, want ErrOutOfMemory", err)
	}
}

// TestArena_CloseIdempotency ensures closing multiple times doesn't double-munmap.
func TestArena_CloseIdempotency(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}

	if err := arena.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("subsequent Close failed: %v", err)
	}
}

// ==============================================================================
// BENCHMARKS
// ==============================================================================

func TestRegionCacheLineSeparation(t *testing.T) {
	if got := unsafe.Sizeof(region{}); got != 512 {
		t.Fatalf("sizeof(Region) = %d, want 512", got)
	}
	if off := unsafe.Offsetof(region{}.cursor); off < regionCacheLineBytes {
		t.Fatalf("Region.cursor offset = %d, want >= %d (separate cache line from hot counters)", off, regionCacheLineBytes)
	}
	if off := unsafe.Offsetof(region{}.freeHeads); off < 2*regionCacheLineBytes {
		t.Fatalf("Region.freeHeads offset = %d, want >= %d (separate cache line from slow-path fields)", off, 2*regionCacheLineBytes)
	}
}
