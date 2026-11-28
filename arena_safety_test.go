//go:build unix

package arena

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
)

// TestArena_OutOfBoundsPanic verifies strict boundary defense in ptr resolution.
func TestArena_OutOfBoundsPanic(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected GetOffset to panic when resolving a pointer outside the arena mapping")
		}
	}()

	invalidPtr := unsafe.Pointer(uintptr(arena.BasePtr()) + uintptr(testMaxArenaSize+4096))
	arena.GetOffset(invalidPtr)
}

func TestRegionBoundaryAndOutOfBoundsOffsets(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	// Occupy region 0 and region 1.
	p0 := mustAllocBatch(t, a, RegionSize-8192, 1)
	p1 := mustAllocBatch(t, a, RegionSize-8192, 1)
	if (p0-HeaderSize)/RegionSize != 0 || (p1-HeaderSize)/RegionSize != 1 {
		t.Fatalf("setup: unexpected regions for p0=%d p1=%d", p0, p1)
	}

	// Boundary offset == (0+1)*RegionSize has its header in region 0, not region 1.
	const boundary = uint64(RegionSize)
	r0Before := a.regions[0].active()
	r1Before := a.regions[1].active()
	a.AddActiveCount(boundary, 1)
	if got0, got1 := a.regions[0].active(), a.regions[1].active(); got0 != r0Before+1 || got1 != r1Before {
		t.Fatalf("boundary AddActiveCount affected wrong region: r0=%d (want %d), r1=%d (want %d)",
			got0, r0Before+1, got1, r1Before)
	}
	a.AddActiveCount(boundary, -1)

	a.regions[0].evacuate.Store(1)
	if !a.NeedsEvacuation(boundary) {
		t.Fatal("NeedsEvacuation at region boundary inspected next region instead of owning region")
	}
	a.regions[0].evacuate.Store(0)

	// Out-of-bounds and misaligned offsets must be rejected.
	invalidOffsets := []uint64{
		a.dataStart,
		a.dataStart + HeaderSize - 8,
		a.size,
		a.size + 64,
		^uint64(0),
		p0 + 1,
	}
	for _, bad := range invalidOffsets {
		func(off uint64) {
			defer func() {
				if recover() == nil {
					t.Errorf("AddActiveCount(%d, 1) did not panic", off)
				}
			}()
			a.AddActiveCount(off, 1)
		}(bad)

		func(off uint64) {
			defer func() {
				if recover() == nil {
					t.Errorf("Free(%d) did not panic", off)
				}
			}()
			a.Free(off)
		}(bad)
	}
	for _, oob := range []uint64{0, a.dataStart, a.size, a.size + 64, ^uint64(0)} {
		if a.NeedsEvacuation(oob) {
			t.Fatalf("NeedsEvacuation(%d) = true, want false", oob)
		}
	}

	a.Free(p0)
	a.Free(p1)
}

func TestActiveCountOverflowProtection(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	p := mustAllocDense(t, a, 64)
	r := &a.regions[(p-HeaderSize)/RegionSize]
	if got := r.active(); got != 1 {
		t.Fatalf("setup: activeCount = %d, want 1", got)
	}

	func() {
		defer func() {
			if recover() == nil {
				t.Error("AllocBatch with count == math.MaxInt32 did not panic on overflow")
			}
		}()
		_, _ = a.AllocBatch(64, math.MaxInt32)
	}()
	if got := r.active(); got != 1 {
		t.Fatalf("activeCount corrupted after AllocBatch overflow: %d", got)
	}

	func() {
		defer func() {
			if recover() == nil {
				t.Error("AddActiveCount with delta == math.MaxInt32 did not panic on overflow")
			}
		}()
		a.AddActiveCount(p, math.MaxInt32)
	}()
	if got := r.active(); got != 1 {
		t.Fatalf("activeCount corrupted after AddActiveCount overflow: %d", got)
	}

	a.Free(p)
}

func TestActiveCountOverflowInAllocAndPopBatch(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	guard := mustAllocDense(t, a, 64)
	p := mustAllocDense(t, a, 64)
	idx := (guard - HeaderSize) / RegionSize
	r := &a.regions[idx]
	a.Free(p)
	a.drainIdleTLABs()

	a.AddActiveCount(guard, math.MaxInt32-1)
	if got := r.active(); got != math.MaxInt32 {
		t.Fatalf("setup: activeCount = %d, want %d", got, math.MaxInt32)
	}

	class1, _ := getSizeClass(mustBlockSize(t, 64))
	func() {
		defer func() {
			if recover() == nil {
				t.Error("PopBatch did not panic on activeCount overflow")
			}
		}()
		a.popBatch(class1, 1)
	}()
	if got := r.active(); got != math.MaxInt32 {
		t.Fatalf("activeCount corrupted after PopBatch overflow: %d", got)
	}
	if hdr := (*blockHeader)(a.GetPtr(p - HeaderSize)); atomic.LoadUint64(&hdr.Size)&blockFreeFlag == 0 {
		t.Fatal("blockFreeFlag was cleared despite PopBatch overflow rollback")
	}

	// Class 0 freelist is empty, so Alloc(48) takes the TLAB path in region 0.
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Alloc via TLAB did not panic on activeCount overflow")
			}
		}()
		_, _ = a.Alloc(48)
	}()
	if got := r.active(); got != math.MaxInt32 {
		t.Fatalf("activeCount corrupted after TLAB Alloc overflow: %d", got)
	}

	a.AddActiveCount(guard, -(math.MaxInt32 - 1))
	q, _, n := a.popBatch(class1, 1)
	if n != 1 || q != p {
		t.Fatalf("expected block %d to remain poppable after rollback, got %d (n=%d)", p, q, n)
	}
	a.Free(q)
	a.Free(guard)
}

func TestDoubleFreeDetected(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	assertDoubleFree := func(off uint64) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil {
				t.Fatal("expected double free to panic")
			}
			if msg, ok := r.(string); !ok || msg != "arena: double free" {
				t.Fatalf("unexpected panic value: %v, want %q", r, "arena: double free")
			}
		}()
		a.Free(off)
	}

	// Classed block: second Free must panic without corrupting freelist or hanging Stats.
	guard := mustAllocDense(t, a, 64)
	p := mustAllocDense(t, a, 64)
	a.Free(p)
	assertDoubleFree(p)

	class, _ := getSizeClass(mustBlockSize(t, 64))
	s := a.Stats()
	if s.FreeBlocksByClass[class] != 1 {
		t.Fatalf("FreeBlocksByClass[%d] = %d, want 1", class, s.FreeBlocksByClass[class])
	}

	// Reallocating clears blockFreeFlag, so one subsequent Free succeeds and a second panics.
	q := mustAllocDense(t, a, 64)
	if q != p {
		t.Fatalf("expected reused offset %d, got %d", p, q)
	}
	a.Free(q)
	assertDoubleFree(q)

	// Large non-classed block double free must also be detected.
	large := mustAllocDense(t, a, 16384)
	a.Free(large)
	assertDoubleFree(large)

	a.Free(guard)

	// Corrupted freelist cycle must not hang Stats().
	b, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init second arena: %v", err)
	}
	defer b.Close()

	g := mustAllocDense(t, b, 64)
	x := mustAllocDense(t, b, 64)
	y := mustAllocDense(t, b, 64)
	b.Free(x)
	b.Free(y)
	b.drainIdleTLABs()
	(*blockHeader)(b.GetPtr(y - HeaderSize)).NextFree = x
	sb := b.Stats()
	if sb.FreeBlocksByClass[class] != maxBlocksPerRegion {
		t.Fatalf("Stats cycle guard: got %d blocks, want cap %d", sb.FreeBlocksByClass[class], maxBlocksPerRegion)
	}
	(*blockHeader)(b.GetPtr(y - HeaderSize)).NextFree = 0
	b.Free(g)
}

func TestCloseRejectsActiveRegionLease(t *testing.T) {
	a, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	off := mustAlloc(t, a, 64)
	idx := (off - HeaderSize) / RegionSize
	a.enterRegion(idx)
	if err := a.Close(); err == nil {
		t.Fatal("expected Close to fail while a region lease is active")
	}
	if a.GetPtr(off) == nil {
		t.Fatal("mapping unmapped after failed Close")
	}
	a.leaveRegion(idx)

	a.Free(off)
	if err := a.Close(); err != nil {
		t.Fatalf("Close after region lease release failed: %v", err)
	}
	if head, _, n := a.popBatch(0, 1); n != 0 || head != 0 {
		t.Fatalf("PopBatch after Close returned head=%d n=%d, want 0", head, n)
	}
	if a.NeedsEvacuation(off) {
		t.Fatal("NeedsEvacuation after Close returned true")
	}
}

func TestFileBackingFlockPreventsConcurrentOpen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "flock.arena")
	const size = 4 * RegionSize
	f1, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f1.Close()
	if err := f1.Truncate(size); err != nil {
		t.Fatal(err)
	}
	f2, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f2.Close()

	a1, err := OpenFile(f1, size)
	if err != nil {
		t.Fatalf("first open failed: %v", err)
	}
	if a2, err := OpenFile(f2, size); err == nil {
		_ = a2.Close()
		_ = a1.Close()
		t.Fatal("expected second concurrent open on same backing file to fail with flock error")
	}
	if err := a1.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}

	a2, err := OpenFile(f2, size)
	if err != nil {
		t.Fatalf("reopen after first Close failed: %v", err)
	}
	if err := a2.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}
}

func TestFileBackingUncleanShutdownAndRecovery(t *testing.T) {
	path := filepath.Join(t.TempDir(), "crash.arena")
	const size = 4 * RegionSize
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}

	a, err := OpenFile(f, size, WithNonMoving())
	if err != nil {
		t.Fatalf("initial open failed: %v", err)
	}
	live := mustAlloc(t, a, 64)
	*(*uint64)(a.GetPtr(live)) = 0x1122334455667788
	dead := mustAlloc(t, a, 64)
	a.Free(dead)

	// Simulate an unclean process crash: flush dirty state and drop mapping/flock without Close().
	mapped := unsafe.Slice((*byte)(a.BasePtr()), int(a.size))
	_ = unix.Msync(mapped, unix.MS_SYNC)
	_ = unix.Munmap(mapped)
	_ = unix.Flock(a.fd, unix.LOCK_UN)
	_ = unix.Close(a.fd)
	a.fd = -1
	a.basePtr.Store(nil)

	if b, err := OpenFile(f, size, WithNonMoving()); err == nil {
		_ = b.Close()
		t.Fatal("expected unclean shutdown error without AllowRecovery")
	} else if !strings.Contains(err.Error(), "unclean shutdown") {
		t.Fatalf("unexpected error: %v", err)
	}

	rec, err := OpenFile(f, size, WithNonMoving(), WithAllowRecovery())
	if err != nil {
		t.Fatalf("reopen with AllowRecovery failed: %v", err)
	}
	defer rec.Close()
	if got := *(*uint64)(rec.GetPtr(live)); got != 0x1122334455667788 {
		t.Fatalf("live payload after recovery = %#x, want 0x1122334455667788", got)
	}
	rec.Free(live)
	if err := rec.Trim(); err != nil {
		t.Fatalf("Trim after recovery failed: %v", err)
	}
	if s := rec.Stats(); s.ActiveClaims != 0 || s.ClaimedBytes != 0 {
		t.Fatalf("unexpected state after recovery Trim: %+v", s)
	}
}

func TestFileBackingSurvivesCallerFileClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "dupfd.arena")
	const size = 4 * RegionSize
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}

	a, err := OpenFile(f, size)
	if err != nil {
		_ = f.Close()
		t.Fatalf("open failed: %v", err)
	}
	// Close caller's *os.File immediately; Arena must operate using its own dup'd fd.
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	p := mustAlloc(t, a, RegionSize-HeaderSize)
	*(*uint64)(a.GetPtr(p)) = 0xabcdef
	a.Free(p)
	if err := a.Trim(); err != nil {
		t.Fatalf("Trim after caller file close failed: %v", err)
	}
	if err := a.Close(); err != nil {
		t.Fatalf("Close after caller file close failed: %v", err)
	}
}
