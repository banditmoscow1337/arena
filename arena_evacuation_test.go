//go:build unix

package arena

import (
	"sync"
	"sync/atomic"
	"testing"
)

// TestArena_EvacuationAndPurge validates the compaction heuristics and MADV_DONTNEED syscalls.
func TestArena_EvacuationAndPurge(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	// Occupy the partial metadata region 0 so the 1.5MB test batch lands in a single full 2MB region.
	if rem0 := arena.regionEnd(0) - arena.regionStart(0); rem0 < 1600*1024 {
		pad := mustAllocBatch(t, arena, rem0-HeaderSize, 1)
		defer arena.Free(pad)
	}

	// RegionSize is 2MB. We need to allocate roughly 1.5MB to stay in the same region,
	// then drop the live bytes below the 40% RelocationWatermark.
	allocSize := uint64(1550) // Pushed to 1600 bytes internally due to headers + alignment
	allocCount := (1500 * 1024) / 1600

	var offsets []uint64
	for i := 0; i < allocCount; i++ {
		offsets = append(offsets, mustAlloc(t, arena, allocSize))
	}

	// Free enough to breach the watermark threshold (< 800KB remaining live bytes)
	freeCount := (1000 * 1024) / 1600
	for i := 0; i < freeCount; i++ {
		arena.Free(offsets[i])
	}

	if !arena.NeedsEvacuation(offsets[freeCount]) {
		t.Fatal("expected region to be marked for evacuation after liveBytes dropped below RelocationWatermark")
	}

	// Free the remainder to trigger activeCount == 0, forcing purgeRegion execution.
	for i := freeCount; i < allocCount; i++ {
		arena.Free(offsets[i])
	}
	// If purgeRegion crashes during madvise, the test suite will fail.
}

// TestArena_PurgeRegionZero ensures purging region 0 protects the arenaMeta header.
func TestArena_PurgeRegionZero(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	// Manually trigger a purge on region 0
	arena.purgeRegion(0)

	// If metadata was unmapped via madvise, accessing bumpOffset would likely fault
	// or return 0 on the next read depending on OS behavior.
	bump := atomic.LoadUint64(&arena.meta.bumpOffset)
	if bump == 0 {
		t.Fatal("FATAL: metadata corrupted or zeroed after purgeRegion(0)")
	}
}

// TestArena_PopBatchSkipsEvacuated verifies free lists are ignored if a region is evacuating.
func TestArena_PopBatchSkipsEvacuated(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	off := mustAlloc(t, arena, 64)
	arena.Free(off) // Pushes to the freeHeads array
	arena.drainIdleTLABs()

	// Force the evacuation flag to mimic a compaction event
	regionIdx := off / RegionSize
	arena.regions[regionIdx].evacuate.Store(1)

	classIdx, _ := getSizeClass(64 + 16)
	head, _, count := arena.popBatch(classIdx, 1)

	if count != 0 || head != 0 {
		t.Fatalf("PopBatch failed to respect evacuation flag; got count=%d, head=%d", count, head)
	}
}

func TestEvacuatingRegionNotReusedForNewTLABs(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	// Allocate ~1.2 MiB into region 0 so cursor crosses 40% while leaving plenty
	// of tail room (> 2 TLABs) in the same region.
	const allocSize = uint64(1550) // class 5: 1600 bytes total
	allocCount := (1200 * 1024) / 1600
	offsets := make([]uint64, 0, allocCount)
	for i := 0; i < allocCount; i++ {
		offsets = append(offsets, mustAlloc(t, a, allocSize))
	}

	// Free enough blocks to drop liveBytes below the 40% watermark and trigger
	// evacuation while keeping live objects in the region.
	const freeCount = 600
	for i := 0; i < freeCount; i++ {
		a.Free(offsets[i])
	}

	guard := offsets[len(offsets)-1]
	evacRegion := (guard - HeaderSize) / RegionSize
	if !a.NeedsEvacuation(guard) {
		t.Fatal("expected region to enter evacuation mode after dropping below watermark")
	}
	cursorBefore := atomic.LoadUint64(&a.regions[evacRegion].cursor)
	if a.regionEnd(evacRegion)-cursorBefore < tlabChunkSize {
		t.Fatalf("setup: evacuating region %d has insufficient tail (%d < %d)",
			evacRegion, a.regionEnd(evacRegion)-cursorBefore, tlabChunkSize)
	}

	strandedBefore := a.Stats().StrandedBytes

	// The next 100 small allocations must not carve any block from the evacuating
	// region and must not repeatedly strand 64 KiB TLAB chunks.
	small := make([]uint64, 0, 100)
	var strandedAfterFirst uint64
	for i := 0; i < 100; i++ {
		off := mustAlloc(t, a, 48)
		if gotRegion := (off - HeaderSize) / RegionSize; gotRegion == evacRegion {
			t.Fatalf("alloc %d reused evacuating region %d (offset=%d)", i, evacRegion, off)
		}
		small = append(small, off)
		if i == 0 {
			strandedAfterFirst = a.Stats().StrandedBytes
		}
	}

	if cursorAfter := atomic.LoadUint64(&a.regions[evacRegion].cursor); cursorAfter > cursorBefore {
		t.Fatalf("evacuating region %d cursor advanced from %d to %d", evacRegion, cursorBefore, cursorAfter)
	}
	strandedAfter := a.Stats().StrandedBytes
	if strandedAfter > strandedBefore+tlabChunkSize {
		t.Fatalf("StrandedBytes inflated from %d to %d (delta %d > tlabChunkSize %d)",
			strandedBefore, strandedAfter, strandedAfter-strandedBefore, tlabChunkSize)
	}
	if strandedAfter != strandedAfterFirst {
		t.Fatalf("StrandedBytes grew after initial TLAB switch: first=%d final=%d",
			strandedAfterFirst, strandedAfter)
	}

	for i := freeCount; i < len(offsets); i++ {
		a.Free(offsets[i])
	}
	for _, off := range small {
		a.Free(off)
	}
}

func TestIndexedEvacuatingRegionsClearFreeMasks(t *testing.T) {
	a, err := New((indexedRegionThreshold + 16) * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	// Enable the availability index by crossing indexedRegionThreshold, then
	// recycle those regions so they are available for the evacuation scenario.
	bootstrap := make([]uint64, indexedRegionThreshold)
	for i := range bootstrap {
		bootstrap[i] = mustAllocBatch(t, a, RegionSize-HeaderSize, 1)
	}
	if a.mode.Load()&modeIndexReady == 0 {
		t.Fatal("setup: expected indexed mode to activate")
	}
	for _, off := range bootstrap {
		a.Free(off)
	}

	class, _ := getSizeClass(64)
	const evacCount = 100
	guards := make([]uint64, 0, evacCount)
	evacRegions := make([]uint64, 0, evacCount)

	for i := 0; i < evacCount; i++ {
		big := mustAllocBatch(t, a, 900*1024, 1)
		rIdx := (big - HeaderSize) / RegionSize
		small := mustAllocDense(t, a, 48)
		guard := mustAllocDense(t, a, 48)
		if (small-HeaderSize)/RegionSize != rIdx || (guard-HeaderSize)/RegionSize != rIdx {
			t.Fatalf("setup %d: expected small/guard in region %d", i, rIdx)
		}

		// Populate freeHeads[class] and freeMasks bit while region is not evacuating.
		a.Free(small)
		a.drainIdleTLABs()
		bit := uint64(1) << (rIdx % 64)
		if atomic.LoadUint64(&a.freeMasks[class*a.maskWords+int(rIdx/64)])&bit == 0 {
			t.Fatalf("setup %d: expected freeMasks bit set for region %d", i, rIdx)
		}

		// Dropping liveBytes below watermark triggers evacuation and clears freeMasks.
		a.Free(big)
		if !a.NeedsEvacuation(guard) {
			t.Fatalf("setup %d: region %d did not enter evacuation", i, rIdx)
		}
		if atomic.LoadUint64(&a.freeMasks[class*a.maskWords+int(rIdx/64)])&bit != 0 {
			t.Fatalf("region %d bit still set in freeMasks after evacuation", rIdx)
		}

		guards = append(guards, guard)
		evacRegions = append(evacRegions, rIdx)
	}

	// Simulate stale bits in freeMasks for all 100 evacuating regions and verify
	// popIndexedBatch clears every stale bit on a single miss (preserving O(1) lookup).
	for _, rIdx := range evacRegions {
		a.setAvailable(class, rIdx)
	}
	if head, _, n := a.popBatch(class, 1); n != 0 || head != 0 {
		t.Fatalf("PopBatch unexpectedly returned block %d (n=%d) from evacuating regions", head, n)
	}
	for w := 0; w < a.maskWords; w++ {
		if mask := atomic.LoadUint64(&a.freeMasks[class*a.maskWords+w]); mask != 0 {
			t.Fatalf("stale freeMasks[%d] = %#x after PopBatch over evacuating regions", w, mask)
		}
	}

	for _, guard := range guards {
		a.Free(guard)
	}
}

func TestPopIndexedBatchTopDownOrder(t *testing.T) {
	a, err := New(16*RegionSize, WithNonMoving())
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	const regionCount = 4
	fillers := make([]uint64, regionCount)
	guards := make([]uint64, regionCount)
	freed := make([]uint64, regionCount)
	regions := make([]uint64, regionCount)

	for i := 0; i < regionCount; i++ {
		fillers[i] = mustAllocBatch(t, a, RegionSize-8192, 1)
		rIdx := (fillers[i] - HeaderSize) / RegionSize
		freed[i] = mustAllocDense(t, a, 48)
		guards[i] = mustAllocDense(t, a, 48)
		if (freed[i]-HeaderSize)/RegionSize != rIdx || (guards[i]-HeaderSize)/RegionSize != rIdx {
			t.Fatalf("setup %d: blocks spilled out of region %d", i, rIdx)
		}
		regions[i] = rIdx
	}
	for _, off := range freed {
		a.Free(off)
	}
	a.drainIdleTLABs()

	class, _ := getSizeClass(64)
	popped := make([]uint64, 0, regionCount)
	for i := regionCount - 1; i >= 0; i-- {
		head, _, n := a.popBatch(class, 1)
		if n != 1 || head == 0 {
			t.Fatalf("pop %d failed: head=%d n=%d", i, head, n)
		}
		gotRegion := (head - HeaderSize) / RegionSize
		if gotRegion != regions[i] {
			t.Fatalf("pop order mismatch: got region %d, want %d", gotRegion, regions[i])
		}
		popped = append(popped, head)
	}
	if head, _, n := a.popBatch(class, 1); n != 0 || head != 0 {
		t.Fatalf("unexpected extra pop: head=%d n=%d", head, n)
	}
	for w := 0; w < a.maskWords; w++ {
		if mask := atomic.LoadUint64(&a.freeMasks[class*a.maskWords+w]); mask != 0 {
			t.Fatalf("freeMasks[%d] = %#x after draining all classes", w, mask)
		}
	}

	for _, off := range popped {
		a.Free(off)
	}
	for _, off := range guards {
		a.Free(off)
	}
	for _, off := range fillers {
		a.Free(off)
	}
}

func TestTrimAndPurgeOutsideReserveMu(t *testing.T) {
	// Verify Close rejects unmapping while a region is in regionPurging.
	a, err := New(4*RegionSize, WithNonMoving())
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	p := mustAlloc(t, a, RegionSize-HeaderSize)
	idx := (p - HeaderSize) / RegionSize
	a.Free(p)
	a.reserveMu.Lock()
	savedFlags := a.regions[idx].flags
	a.regions[idx].flags = regionPurging
	a.reserveMu.Unlock()
	if err := a.Close(); err == nil {
		t.Fatal("expected Close to fail while a region is purging")
	}
	a.reserveMu.Lock()
	a.regions[idx].flags = savedFlags
	a.reserveMu.Unlock()
	if err := a.Close(); err != nil {
		t.Fatalf("Close after purging cleared failed: %v", err)
	}

	// Stress concurrent Alloc/Free while Trim purges 32 empty regions one by one
	// outside reserveMu.
	const purgeRegions = 32
	b, err := New((purgeRegions+8)*RegionSize, WithNonMoving())
	if err != nil {
		t.Fatalf("failed to init stress arena: %v", err)
	}
	defer b.Close()

	big := make([]uint64, purgeRegions)
	for i := range big {
		big[i] = mustAllocBatch(t, b, RegionSize-HeaderSize, 1)
	}
	for _, off := range big {
		b.Free(off)
	}

	var wg sync.WaitGroup
	var stop atomic.Bool
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				off, err := b.Alloc(256)
				if err != nil {
					t.Errorf("concurrent Alloc failed: %v", err)
					return
				}
				*(*uint64)(b.GetPtr(off)) = 0xdeadbeef
				b.Free(off)
			}
		}()
	}
	if err := b.Trim(); err != nil {
		stop.Store(true)
		wg.Wait()
		t.Fatalf("Trim failed: %v", err)
	}
	stop.Store(true)
	wg.Wait()

	if err := b.Trim(); err != nil {
		t.Fatalf("final Trim failed: %v", err)
	}
	s := b.Stats()
	if s.PurgeCalls < purgeRegions {
		t.Fatalf("PurgeCalls = %d, want >= %d", s.PurgeCalls, purgeRegions)
	}
	if s.ActiveClaims != 0 || s.ClaimedBytes != 0 {
		t.Fatalf("leaked claims after concurrent Trim: %+v", s)
	}
}
