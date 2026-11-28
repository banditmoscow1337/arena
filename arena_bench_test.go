//go:build unix

package arena

import (
	"sync/atomic"
	"testing"
	"unsafe"
)

var (
	ptrSink unsafe.Pointer
	offSink uint64
)

// BenchmarkArena_BumpOnly measures live working-set bump/TLAB allocation throughput
// without immediate Free on every operation.
func BenchmarkArena_BumpOnly(b *testing.B) {
	a, err := New(256 * RegionSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	const batch = 4096
	var live [batch]uint64
	n := 0
	b.ResetTimer()
	b.ReportAllocs()

	for b.Loop() {
		off, err := a.Alloc(128)
		if err != nil {
			b.Fatal(err)
		}
		live[n] = off
		n++
		if n == batch {
			b.StopTimer()
			for i := 0; i < batch; i++ {
				a.Free(live[i])
			}
			_ = a.Trim()
			n = 0
			b.StartTimer()
		}
	}
	b.StopTimer()
	for i := 0; i < n; i++ {
		a.Free(live[i])
	}
	offSink = live[0]
}

// BenchmarkArena_AllocFree_SingleClass measures single-thread alloc+free reuse throughput.
func BenchmarkArena_AllocFree_SingleClass(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	var last uint64
	b.ResetTimer()
	b.ReportAllocs()

	for b.Loop() {
		off, _ := a.Alloc(128)
		last = off
		a.Free(off)
	}
	offSink = last
}

// BenchmarkArena_AllocFree_Parallel hammers single-class free-list pop/push contention.
func BenchmarkArena_AllocFree_Parallel(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	b.ResetTimer()
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			off, _ := a.Alloc(256)
			a.Free(off)
		}
	})
}

// BenchmarkArena_LargeAlloc_Parallel measures concurrent direct/large allocations
// strictly above the 8192-byte small size-class ceiling.
func BenchmarkArena_LargeAlloc_Parallel(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	b.ResetTimer()
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			off, _ := a.Alloc(32768)
			a.Free(off)
		}
	})
}

// BenchmarkArena_MixedWorkload_Parallel models a realistic multi-worker workload:
// mixed sizes (32 B - 32 KiB), a 1024-object live window per worker, and periodic Trim.
func BenchmarkArena_MixedWorkload_Parallel(b *testing.B) {
	a, err := New(256*RegionSize, WithNonMoving())
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	sizes := [...]uint64{32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768}
	var nextWorker atomic.Uint64

	b.ResetTimer()
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		id := nextWorker.Add(1) - 1
		const window = 1024
		var ring [window]uint64
		var step uint64
		for pb.Next() {
			slot := step & (window - 1)
			if prev := ring[slot]; prev != 0 {
				a.Free(prev)
			}
			sz := sizes[(step+id)%uint64(len(sizes))]
			off, err := a.Alloc(sz)
			if err != nil {
				b.Fatal(err)
			}
			*(*byte)(a.GetPtr(off)) = byte(step)
			ring[slot] = off
			step++
			if id == 0 && step&4095 == 0 {
				_ = a.Trim()
			}
		}
		for _, off := range ring {
			if off != 0 {
				a.Free(off)
			}
		}
	})
}

// BenchmarkArena_AllocBatch measures throughput of chunked allocations vs single bumps.
func BenchmarkArena_AllocBatch(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	chunkSize := uint64(64 * 16)
	items := int32(16)
	var last uint64

	b.ResetTimer()
	b.ReportAllocs()

	for b.Loop() {
		off, _ := a.AllocBatch(chunkSize, items)
		last = off
		a.AddActiveCount(off, -(items - 1))
		a.Free(off)
	}
	offSink = last
}

// BenchmarkArena_GetPtr measures pointer resolution without dead-code elimination.
func BenchmarkArena_GetPtr(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	var offs [64]uint64
	for i := range offs {
		offs[i] = mustAlloc(b, a, 64)
	}
	var p unsafe.Pointer
	b.ResetTimer()
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		p = a.GetPtr(offs[i&63])
	}
	ptrSink = p
}

func BenchmarkArena_MultiClass_Parallel(b *testing.B) {
	a, err := New(testMaxArenaSize)
	if err != nil {
		b.Fatalf("failed to init arena: %v", err)
	}
	defer a.Close()

	sizes := [...]uint64{48, 112, 256, 496, 1072, 1584, 2160, 4208}
	var nextWorker atomic.Uint64
	b.ResetTimer()
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		sz := sizes[(nextWorker.Add(1)-1)%uint64(len(sizes))]
		for pb.Next() {
			off, _ := a.Alloc(sz)
			a.Free(off)
		}
	})
}
