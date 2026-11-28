//go:build unix

package arena

import (
	"math/rand"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"
)

// TestArena_ConcurrentAllocFree blasts the arena with parallel access to verify
// atomics and free lists don't corrupt under heavy contention.
func TestArena_ConcurrentAllocFree(t *testing.T) {
	arena, err := New(testMaxArenaSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer arena.Close()

	var wg sync.WaitGroup
	numWorkers := 16
	allocsPerWorker := 5000

	wg.Add(numWorkers)
	for i := 0; i < numWorkers; i++ {
		go func() {
			defer wg.Done()
			var localOffsets []uint64

			// Allocation phase
			for j := 0; j < allocsPerWorker; j++ {
				// Mix between size classes and direct large-alloc chunks
				sz := uint64(rand.Intn(2048) + 16)
				localOffsets = append(localOffsets, mustAlloc(t, arena, sz))
			}

			// Reclaim phase
			for _, off := range localOffsets {
				arena.Free(off)
			}
		}()
	}
	wg.Wait()
}

func TestConcurrentCloseIdempotent(t *testing.T) {
	a, err := New(4 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	off := mustAlloc(t, a, 64)
	if a.GetPtr(off) == nil {
		t.Fatal("expected non-nil pointer before Close")
	}

	const workers = 16
	start := make(chan struct{})
	errs := make([]error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := 0; i < workers; i++ {
		go func(idx int) {
			defer wg.Done()
			<-start
			errs[idx] = a.Close()
		}(i)
	}
	close(start)
	wg.Wait()

	for i, cerr := range errs {
		if cerr != nil {
			t.Fatalf("Close worker %d returned error: %v", i, cerr)
		}
	}
	if ptr := a.GetPtr(off); ptr != nil {
		t.Fatalf("GetPtr after Close returned %v, want nil", ptr)
	}
	if base := a.BasePtr(); base != nil {
		t.Fatalf("BasePtr after Close returned %v, want nil", base)
	}
	if err := a.Close(); err != nil {
		t.Fatalf("repeat Close returned error: %v", err)
	}
	if err := a.Trim(); err == nil {
		t.Fatal("expected Trim after Close to return error")
	}

	// Verify Close rolls back its closed state if an active allocator is in flight.
	b, err := New(2 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init second arena: %v", err)
	}
	off2 := mustAlloc(t, b, 64)
	tlab := b.acquireTLAB()
	if err := b.Close(); err == nil {
		t.Fatal("expected Close to fail while a TLAB is active")
	}
	if b.GetPtr(off2) == nil {
		t.Fatal("mapping became inaccessible after failed Close")
	}
	b.releaseTLAB(tlab)
	if err := b.Close(); err != nil {
		t.Fatalf("Close after releasing active TLAB failed: %v", err)
	}
	if b.GetPtr(off2) != nil {
		t.Fatal("GetPtr after second arena Close returned non-nil")
	}
}

func TestHighContention64GoroutinesNoSpinlocks(t *testing.T) {
	a, err := New(32 * RegionSize)
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	const workers = 64
	const iters = 500
	sizes := [...]uint64{48, 128, 256, 512, 1024, 2048, 4096}

	var wg sync.WaitGroup
	var stopStats atomic.Bool
	wg.Add(1)
	go func() {
		defer wg.Done()
		for !stopStats.Load() {
			_ = a.Stats()
			runtime.Gosched()
		}
	}()

	var workerWG sync.WaitGroup
	workerWG.Add(workers)
	for w := 0; w < workers; w++ {
		go func(id uint64) {
			defer workerWG.Done()
			for i := 0; i < iters; i++ {
				sz := sizes[(int(id)+i)%len(sizes)]
				off := mustAlloc(t, a, sz)
				tag := (id << 32) | uint64(i+1)
				*(*uint64)(a.GetPtr(off)) = tag
				if got := *(*uint64)(a.GetPtr(off)); got != tag {
					t.Errorf("worker %d iter %d payload corrupted: got %#x, want %#x", id, i, got, tag)
				}
				a.Free(off)
			}
		}(uint64(w))
	}
	workerWG.Wait()
	stopStats.Store(true)
	wg.Wait()

	if err := a.Trim(); err != nil {
		t.Fatalf("Trim failed: %v", err)
	}
	if s := a.Stats(); s.ActiveClaims != 0 || s.ClaimedBytes != 0 {
		t.Fatalf("leaked claims after 64-goroutine contention: %+v", s)
	}
}

func TestShadowTrackerConcurrentAllocFreeTrimStats(t *testing.T) {
	a, err := New(64*RegionSize, WithNonMoving())
	if err != nil {
		t.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	type shadowRec struct {
		start uint64
		end   uint64
		size  uint64
		mark  byte
	}
	var (
		shadowMu sync.Mutex
		live     = make(map[uint64]shadowRec)
		stopBg   atomic.Bool
	)

	var bgWG sync.WaitGroup
	bgWG.Add(1)
	go func() {
		defer bgWG.Done()
		for !stopBg.Load() {
			if err := a.Trim(); err != nil {
				t.Errorf("Trim failed: %v", err)
				return
			}
			_ = a.Stats()
			runtime.Gosched()
		}
	}()

	const workers = 8
	const iters = 400
	sizes := [...]uint64{16, 48, 128, 256, 1024, 4096, 8192, 16384, 32768}

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func(id int) {
			defer wg.Done()
			const window = 32
			var slots [window]uint64
			for i := 0; i < iters; i++ {
				s := i % window
				if oldOff := slots[s]; oldOff != 0 {
					shadowMu.Lock()
					rec, ok := live[oldOff]
					if !ok {
						shadowMu.Unlock()
						t.Errorf("worker %d: missing shadow record for %d", id, oldOff)
						return
					}
					buf := unsafe.Slice((*byte)(a.GetPtr(oldOff)), int(rec.size))
					if buf[0] != rec.mark || buf[len(buf)/2] != rec.mark^0x33 || buf[len(buf)-1] != rec.mark^0x5a {
						shadowMu.Unlock()
						t.Errorf("worker %d: payload corrupted at offset %d", id, oldOff)
						return
					}
					delete(live, oldOff)
					shadowMu.Unlock()
					a.Free(oldOff)
					slots[s] = 0
				}

				sz := sizes[(id+i)%len(sizes)]
				off, err := a.Alloc(sz)
				if err != nil {
					t.Errorf("worker %d iter %d: Alloc(%d) failed: %v", id, i, sz, err)
					return
				}
				capBytes := a.PayloadCapacity(off)
				rec := shadowRec{
					start: off - HeaderSize,
					end:   off + capBytes,
					size:  sz,
					mark:  byte((id*31 + i) & 0xff),
				}
				shadowMu.Lock()
				if _, dup := live[off]; dup {
					shadowMu.Unlock()
					t.Errorf("worker %d: duplicate live offset %d", id, off)
					return
				}
				for otherOff, other := range live {
					if rec.start < other.end && other.start < rec.end {
						shadowMu.Unlock()
						t.Errorf("worker %d: overlapping ranges [%d,%d) and [%d,%d) (offs %d, %d)",
							id, rec.start, rec.end, other.start, other.end, off, otherOff)
						return
					}
				}
				live[off] = rec
				buf := unsafe.Slice((*byte)(a.GetPtr(off)), int(sz))
				buf[0] = rec.mark
				buf[len(buf)/2] = rec.mark ^ 0x33
				buf[len(buf)-1] = rec.mark ^ 0x5a
				shadowMu.Unlock()
				slots[s] = off
			}
			for _, off := range slots {
				if off == 0 {
					continue
				}
				shadowMu.Lock()
				rec := live[off]
				buf := unsafe.Slice((*byte)(a.GetPtr(off)), int(rec.size))
				if buf[0] != rec.mark || buf[len(buf)/2] != rec.mark^0x33 || buf[len(buf)-1] != rec.mark^0x5a {
					shadowMu.Unlock()
					t.Errorf("worker %d: final payload corrupted at offset %d", id, off)
					return
				}
				delete(live, off)
				shadowMu.Unlock()
				a.Free(off)
			}
		}(w)
	}
	wg.Wait()
	stopBg.Store(true)
	bgWG.Wait()

	if err := a.Trim(); err != nil {
		t.Fatalf("final Trim failed: %v", err)
	}
	if s := a.Stats(); s.ActiveClaims != 0 || s.ClaimedBytes != 0 {
		t.Fatalf("leaked claims after shadow tracker stress test: %+v", s)
	}
}
