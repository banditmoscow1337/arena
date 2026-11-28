//go:build unix

package arena

import (
	"math/bits"
	"sync/atomic"
	"unsafe"
)

func (a *Arena) tryPopClass(class int) uint64 {
	head, _, n := a.tryPopClassBatch(class, 1)
	if n != 0 {
		return head
	}
	return 0
}

func (a *Arena) tryPopClassBatch(class, max int) (uint64, uint64, int) {
	if class < 0 || class >= SizeClassCount {
		return 0, 0, 0
	}
	gen := a.classGen[class].free.Load()
	if gen == a.classGen[class].empty.Load() {
		return 0, 0, 0
	}
	if head, tail, n := a.popBatch(class, max); n != 0 {
		return head, tail, n
	}
	for {
		cur := a.classGen[class].empty.Load()
		if cur >= gen || a.classGen[class].empty.CompareAndSwap(cur, gen) {
			break
		}
	}
	return 0, 0, 0
}

func (a *Arena) pushFreeBlock(idx uint64, class int, offset uint64, h *blockHeader) {
	r := &a.regions[idx]
	mu := a.headLock(idx, class)
	mu.Lock()
	h.NextFree = atomic.LoadUint64(&r.freeHeads[class])
	if a.mode.Load()&modeIndexTracking != 0 && (a.watermark == 0 || r.evacuate.Load() == 0) {
		a.setAvailable(class, idx)
	}
	atomic.StoreUint64(&r.freeHeads[class], offset)
	mu.Unlock()
	a.classGen[class].free.Add(1)
}

// popRegionFreeListLocked detaches up to max blocks from headAddr inside region r.
// Caller must hold both the region lease (enterRegion) and the matching headLock.
// Returns ok == false if active count would overflow (accounting is rolled back).
func (a *Arena) popRegionFreeListLocked(r *region, headAddr *uint64, head uint64, max int) (tail uint64, count int, ok bool) {
	base := unsafe.Pointer(a.basePtr.Load())
	tail = head
	h := (*blockHeader)(unsafe.Add(base, uintptr(tail-HeaderSize)))
	next := h.NextFree
	firstSize := atomic.LoadUint64(&h.Size) &^ blockFreeFlag
	charged := int32(firstSize)
	count = 1
	for count < max && next != 0 {
		tail = next
		h = (*blockHeader)(unsafe.Add(base, uintptr(tail-HeaderSize)))
		next = h.NextFree
		charged += int32(atomic.LoadUint64(&h.Size) &^ blockFreeFlag)
		count++
	}
	if n, _ := r.addAccounting(int32(count), charged); n <= 0 {
		r.addAccounting(-int32(count), -charged)
		return 0, 0, false
	}
	if count == 1 {
		atomic.StoreUint64(&h.Size, firstSize)
	} else {
		for cur := head; ; {
			ch := (*blockHeader)(unsafe.Add(base, uintptr(cur-HeaderSize)))
			rawSize := atomic.LoadUint64(&ch.Size) &^ blockFreeFlag
			atomic.StoreUint64(&ch.Size, rawSize)
			if cur == tail {
				break
			}
			cur = ch.NextFree
		}
	}
	h.NextFree = 0
	atomic.StoreUint64(headAddr, next)
	return tail, count, true
}

// popBatch keeps the original tight scan for small default arenas. NonMoving
// and large default arenas use an availability index with the same ownership,
// head locks and reclamation.
func (a *Arena) popBatch(classIdx int, max int) (headOff, tailOff uint64, count int) {
	if classIdx < 0 || classIdx >= SizeClassCount || max <= 0 || a.closed.Load() {
		return 0, 0, 0
	}
	if a.mode.Load()&modeIndexReady != 0 {
		return a.popIndexedBatch(classIdx, max)
	}
	startRegion := atomic.LoadUint64(&a.meta.bumpOffset) / RegionSize
	if startRegion >= uint64(len(a.regions)) {
		startRegion = uint64(len(a.regions) - 1)
	}
	for r := int(startRegion); r >= 0; r-- {
		region := &a.regions[r]
		headAddr := &region.freeHeads[classIdx]
		if region.evacuate.Load() == 1 || atomic.LoadUint64(headAddr) == 0 {
			continue
		}
		// Keep the region leased until the removed blocks regain their claims.
		a.enterRegion(uint64(r))
		if a.closed.Load() {
			a.leaveRegion(uint64(r))
			return 0, 0, 0
		}
		if region.evacuate.Load() == 1 {
			a.leaveRegion(uint64(r))
			continue
		}
		mu := a.headLock(uint64(r), classIdx)
		mu.Lock()
		head := atomic.LoadUint64(headAddr)
		if head == 0 {
			mu.Unlock()
			a.leaveRegion(uint64(r))
			continue
		}
		last, n, ok := a.popRegionFreeListLocked(region, headAddr, head, max)
		if !ok {
			mu.Unlock()
			a.leaveRegion(uint64(r))
			panic("arena: active count overflow")
		}
		mu.Unlock()
		a.leaveRegion(uint64(r))
		return head, last, n
	}
	return 0, 0, 0
}

// popIndexedBatch returns an owned chain from one region, with the last NextFree == 0.
// An availability bitmap avoids walking every region on each allocation miss.
func (a *Arena) popIndexedBatch(class, max int) (head, tail uint64, count int) {
	if class < 0 || class >= SizeClassCount || max <= 0 {
		return
	}
	// The bitmap is a conservative index: keep a bit set when a pop empties a
	// list, and clear it on the next miss under the head lock. Hot alloc/free
	// pairs then avoid two atomic bitmap writes and a global counter per pair.
	bump := atomic.LoadUint64(&a.meta.bumpOffset)
	if bump == 0 {
		return 0, 0, 0
	}
	highest := (bump - 1) / RegionSize
	if highest >= uint64(len(a.regions)) {
		highest = uint64(len(a.regions) - 1)
	}
	highestWord := int(highest / 64)
	idx := highest
	w, curWord, mask := highestWord, highestWord, uint64(0)
	first := true
	for {
		r := &a.regions[idx]
		// Resolve the newest region directly; misses scan the bitmap top-down.
		needVisit := !first
		if first {
			needVisit = (r.evacuate.Load() == 0 && atomic.LoadUint64(&r.freeHeads[class]) != 0) ||
				(a.mode.Load()&modeIndexTracking != 0 &&
					atomic.LoadUint64(&a.freeMasks[class*a.maskWords+highestWord])&(uint64(1)<<(highest%64)) != 0)
		}
		if needVisit {
			a.enterRegion(idx)
			if a.closed.Load() {
				a.leaveRegion(idx)
				return 0, 0, 0
			}
			mu := a.headLock(idx, class)
			mu.Lock()
			head = atomic.LoadUint64(&r.freeHeads[class])
			if r.evacuate.Load() == 0 && head != 0 {
				var ok bool
				tail, count, ok = a.popRegionFreeListLocked(r, &r.freeHeads[class], head, max)
				if !ok {
					mu.Unlock()
					a.leaveRegion(idx)
					panic("arena: active count overflow")
				}
				mu.Unlock()
				a.leaveRegion(idx)
				return
			}
			if a.mode.Load()&modeIndexTracking != 0 {
				a.clearAvailable(class, idx)
			}
			mu.Unlock()
			a.leaveRegion(idx)
		}
		first = false
		for mask == 0 {
			if w < 0 {
				return 0, 0, 0
			}
			curWord = w
			mask = atomic.LoadUint64(&a.freeMasks[class*a.maskWords+w])
			if w == highestWord {
				mask &^= uint64(1) << (highest % 64)
			}
			w--
		}
		bit := 63 - bits.LeadingZeros64(mask)
		mask &^= uint64(1) << uint(bit)
		idx = uint64(curWord*64 + bit)
	}
}

// enableIndexLocked runs under reserveMu, or during exclusive construction.
// Free starts indexing under its head lock before the initial scan. popBatch
// retains the old scan until the initial index is complete, so no free block
// can be missed during the transition. Bits remain conservative after a pop.
func (a *Arena) enableIndexLocked() {
	if a.mode.Load()&modeIndexReady != 0 {
		return
	}
	words := int((a.meta.nextRegion + 63) / 64)
	for class := 0; class < SizeClassCount; class++ {
		for w := 0; w < words; w++ {
			atomic.StoreUint64(&a.freeMasks[class*a.maskWords+w], 0)
		}
	}
	a.mode.Or(modeIndexTracking)
	for idx := a.dataStart / RegionSize; idx < a.meta.nextRegion; idx++ {
		r := &a.regions[idx]
		for class := range r.freeHeads {
			mu := a.headLock(idx, class)
			mu.Lock()
			head := atomic.LoadUint64(&r.freeHeads[class])
			if head != 0 && r.evacuate.Load() == 0 {
				a.setAvailable(class, idx)
			} else {
				a.clearAvailable(class, idx)
			}
			mu.Unlock()
		}
	}
	a.mode.Or(modeIndexReady)
}

func (a *Arena) setAvailable(class int, idx uint64) {
	addr := &a.freeMasks[class*a.maskWords+int(idx/64)]
	bit := uint64(1) << (idx % 64)
	if atomic.LoadUint64(addr)&bit == 0 {
		atomic.OrUint64(addr, bit)
	}
}

func (a *Arena) clearAvailable(class int, idx uint64) {
	addr := &a.freeMasks[class*a.maskWords+int(idx/64)]
	bit := uint64(1) << (idx % 64)
	if atomic.LoadUint64(addr)&bit != 0 {
		atomic.AndUint64(addr, ^bit)
	}
}

func (a *Arena) clearRegionIndex(idx uint64) {
	if a.mode.Load()&modeIndexTracking == 0 {
		return
	}
	r := &a.regions[idx]
	for class := range r.freeHeads {
		mu := a.headLock(idx, class)
		mu.Lock()
		if r.evacuate.Load() != 0 {
			a.clearAvailable(class, idx)
		}
		mu.Unlock()
	}
}
