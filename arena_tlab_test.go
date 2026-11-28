//go:build unix

package arena

import (
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"
)

func TestReview64ReuseRestoresRegionAccounting(t *testing.T) {
	a := reviewArena(t)
	p := mustAllocDense(t, a, 120)
	_ = mustAllocDense(t, a, 120)
	r := &a.regions[(p-HeaderSize)/RegionSize]
	a.Free(p)
	q := mustAlloc(t, a, 120)
	if q != p {
		t.Fatalf("setup: got different block %d instead of %d", q, p)
	}
	if c, b := r.active(), r.live(); c != 2 || b != 544 {
		t.Fatalf("after reuse: activeCount=%d liveBytes=%d; want 2 and 544", c, b)
	}
}

func TestReview64DenseBlockIsLargeEnoughWhenReused(t *testing.T) {
	a := reviewArena(t)
	p := mustAllocDense(t, a, 64) // 80-byte block before size-class rounding
	_ = mustAllocDense(t, a, 112)
	a.Free(p)
	q := mustAlloc(t, a, 112)
	if q != p {
		t.Fatalf("setup: block was not reused; got %d instead of %d", q, p)
	}
	h := (*blockHeader)(a.GetPtr(q - HeaderSize))
	if h.Size < 112+HeaderSize {
		t.Fatalf("112-byte request got only %d payload bytes at %d", h.Size-HeaderSize, q)
	}
}

func TestReview64ReuseDoesNotPurgeLiveMemory(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("checks Linux anonymous MADV_DONTNEED behavior")
	}
	a := reviewArena(t)
	_ = mustAllocDense(t, a, RegionSize-HeaderSize)
	p := mustAllocDense(t, a, 120)
	guard := mustAllocDense(t, a, 120)
	a.Free(p)
	q := mustAlloc(t, a, 120)
	if q != p {
		t.Fatal("setup: block was not reused")
	}
	const magic = uint64(0x1234567890abcdef)
	*(*uint64)(a.GetPtr(q)) = magic
	a.Free(guard)
	if got := *(*uint64)(a.GetPtr(q)); got != magic {
		t.Fatalf("live allocation was purged: value=%#x; want %#x", got, magic)
	}
}

func TestReview64AllocationSizeDoesNotWrap(t *testing.T) {
	a := reviewArena(t)
	if _, err := a.Alloc(^uint64(0)); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Alloc(MaxUint64) err = %v, want ErrInvalidSize", err)
	}
}

func TestReview64TLABLiveBytesAreAccountedBeforeFree(t *testing.T) {
	a := reviewArena(t)
	p := mustAlloc(t, a, 64)
	r := &a.regions[(p-HeaderSize)/RegionSize]
	a.Free(p)
	if b := r.live(); b < 0 {
		t.Fatalf("negative liveBytes after one alloc/free: %d", b)
	}
}

func TestReview64ArenaRejectsTooSmallMapping(t *testing.T) {
	a, err := New(uint64(unsafe.Sizeof(uint64(0))))
	if err == nil {
		_ = a.Close()
		t.Fatal("mapping too small for arena metadata was accepted")
	}
}

func TestFixedTLABPool1000Goroutines(t *testing.T) {
	a, err := New(64 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	wantTLABs := uint64(max(runtime.GOMAXPROCS(0)*2, defaultTLABs))
	if got := a.Stats().RegisteredTLABs; got != wantTLABs {
		t.Fatalf("initial RegisteredTLABs = %d, want %d", got, wantTLABs)
	}

	runWave := func() {
		const workers = 1000
		const iters = 200
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func(id uint64) {
				defer wg.Done()
				for i := uint64(0); i < iters; i++ {
					off := mustAlloc(t, a, 64)
					tag := (id << 32) | i
					*(*uint64)(a.GetPtr(off)) = tag
					if got := *(*uint64)(a.GetPtr(off)); got != tag {
						t.Errorf("worker %d iter %d payload corrupted: got %#x, want %#x", id, i, got, tag)
					}
					a.Free(off)
				}
			}(uint64(w))
		}
		wg.Wait()
	}

	runWave()
	if got := a.Stats().RegisteredTLABs; got != wantTLABs {
		t.Fatalf("RegisteredTLABs after wave 1 = %d, want %d", got, wantTLABs)
	}

	runtime.GC()
	runtime.GC()
	runWave()
	if got := a.Stats().RegisteredTLABs; got != wantTLABs {
		t.Fatalf("RegisteredTLABs after GC + wave 2 = %d, want %d", got, wantTLABs)
	}

	if err := a.Trim(); err != nil {
		t.Fatalf("Trim failed: %v", err)
	}
	if s := a.Stats(); s.ActiveClaims != 0 || s.ClaimedBytes != 0 {
		t.Fatalf("leaked claims after Trim: %+v", s)
	}

	// Verify allocDirect fallback when all fixed TLAB slots are busy.
	b, err := New(4*RegionSize, WithNumTLABs(2))
	if err != nil {
		t.Fatalf("failed to init custom-TLAB arena: %v", err)
	}
	defer b.Close()
	if got := b.Stats().RegisteredTLABs; got != 2 {
		t.Fatalf("custom RegisteredTLABs = %d, want 2", got)
	}
	t1 := b.acquireTLAB()
	t2 := b.acquireTLAB()
	if t1 == nil || t2 == nil {
		t.Fatal("expected to acquire both TLAB slots")
	}
	if b.acquireTLAB() != nil {
		t.Fatal("expected nil when all TLAB slots are busy")
	}
	off := mustAlloc(t, b, 48)
	if off == 0 {
		t.Fatal("Alloc failed to fall back to allocDirect when TLABs were saturated")
	}
	b.Free(off)
	b.releaseTLAB(t1)
	b.releaseTLAB(t2)
}

func TestTLABNoFakeClaimsOrEvacuationSkew(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	// Single Alloc(16) + Free(off) must not leave fake +1023 claims or +65472 liveBytes.
	off := mustAlloc(t, a, 16)
	idx := (off - HeaderSize) / RegionSize
	r := &a.regions[idx]
	if got := r.active(); got != 1 {
		t.Fatalf("activeCount after Alloc(16) = %d, want 1", got)
	}
	if got := r.live(); got != 64 {
		t.Fatalf("liveBytes after Alloc(16) = %d, want 64", got)
	}
	a.Free(off)
	a.drainIdleTLABs()
	if got := r.active(); got != 0 {
		t.Fatalf("activeCount after Free = %d, want 0 (no fake TLAB claims)", got)
	}
	if got := r.live(); got != 0 {
		t.Fatalf("liveBytes after Free = %d, want 0", got)
	}

	// Idle TLABs pinned in a region must not skew liveBytes or suppress NeedsEvacuation.
	b, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init second arena: %v", err)
	}
	defer b.Close()

	big := mustAllocBatch(t, b, 900*1024, 1)
	guard := mustAllocDense(t, b, 64)
	evacIdx := (big - HeaderSize) / RegionSize
	var pinned []*localTLAB
	for i := 0; i < 16; i++ {
		tlab := b.acquireTLAB()
		if tlab == nil {
			t.Fatalf("setup %d: failed to acquire TLAB", i)
		}
		chunk, err := b.tryReserveTLAB(tlabChunkSize)
		if err != nil || chunk == 0 || chunk/RegionSize != evacIdx {
			t.Fatalf("setup %d: expected TLAB chunk in region %d, got off=%d err=%v", i, evacIdx, chunk, err)
		}
		tlab.offset = chunk
		tlab.regionIdx = evacIdx
		tlab.rem = tlabChunkSize
		pinned = append(pinned, tlab)
	}
	for _, tlab := range pinned {
		b.releaseTLAB(tlab)
	}

	b.Free(big)
	if !b.NeedsEvacuation(guard) {
		t.Fatal("idle TLABs prevented region from entering evacuation mode")
	}
	b.Free(guard)
	if err := b.Trim(); err != nil {
		t.Fatalf("Trim failed: %v", err)
	}
	if s := b.Stats(); s.ActiveClaims != 0 || s.ClaimedBytes != 0 || s.StrandedBytes != 0 {
		t.Fatalf("expected clean state after Trim: %+v", s)
	}

	// Refunding a TLAB at the region tail rewinds cursor instead of stranding bytes.
	c, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init third arena: %v", err)
	}
	defer c.Close()

	p := mustAlloc(t, c, 48)
	if err := c.Trim(); err != nil {
		t.Fatalf("Trim failed: %v", err)
	}
	if s := c.Stats(); s.StrandedBytes != 0 {
		t.Fatalf("StrandedBytes after tail TLAB refund = %d, want 0", s.StrandedBytes)
	}
	c.Free(p)
}

func TestExhaustedTLABUnpinsRegionImmediately(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	const blocksPerTLAB = tlabChunkSize / 64 // 1024 blocks of class 0 (64 B)
	offsets := make([]uint64, blocksPerTLAB)
	for i := range offsets {
		offsets[i] = mustAlloc(t, a, 48)
	}
	idx := (offsets[0] - HeaderSize) / RegionSize
	if got := a.tlabPins[idx].Load(); got != 0 {
		t.Fatalf("tlabPins after exhausting TLAB = %d, want 0", got)
	}
	for _, off := range offsets {
		a.Free(off)
	}
	a.drainIdleTLABs()
	if a.regions[idx].flags&regionReusable == 0 {
		t.Fatalf("region %d was not recycled immediately after Free despite exhausted TLAB", idx)
	}
}

func TestNonTailTLABRefundCarvesRemainder(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	// Allocate one small block via TLAB, then advance r.cursor past the TLAB chunk
	// with a direct allocation so the TLAB is no longer at the region tail.
	p := mustAlloc(t, a, 48)
	idx := (p - HeaderSize) / RegionSize
	stopper := mustAllocBatch(t, a, 128, 1)
	if (stopper-HeaderSize)/RegionSize != idx {
		t.Fatalf("setup: expected stopper in region %d", idx)
	}

	if err := a.Trim(); err != nil {
		t.Fatalf("Trim failed: %v", err)
	}
	s := a.Stats()
	if s.StrandedBytes != 0 {
		t.Fatalf("StrandedBytes after non-tail TLAB carve = %d, want 0", s.StrandedBytes)
	}
	if s.FreeListBytes == 0 {
		t.Fatal("expected non-tail TLAB remainder to be carved into free lists")
	}

	// Subsequent allocation in a carved class (8192 B) should reuse the carved blocks without moving cursor.
	cursorBefore := atomic.LoadUint64(&a.regions[idx].cursor)
	q := mustAlloc(t, a, 8000)
	if cursorAfter := atomic.LoadUint64(&a.regions[idx].cursor); cursorAfter != cursorBefore {
		t.Fatalf("cursor moved from %d to %d instead of reusing carved TLAB blocks", cursorBefore, cursorAfter)
	}

	a.Free(q)
	a.Free(p)
	a.Free(stopper)
}
