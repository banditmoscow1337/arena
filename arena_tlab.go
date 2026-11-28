//go:build unix

package arena

import (
	"sync/atomic"
	"unsafe"

	"golang.org/x/sys/cpu"
)

type tlabFreeCache struct {
	heads  [tlabCacheClasses]uint64
	counts [tlabCacheClasses]uint16
	_      cpu.CacheLinePad
}

type localTLAB struct {
	offset     uint64
	rem        uint32
	resPending uint32
	regionIdx  uint64
	inUse      atomic.Bool
	_          [100]byte
}

func (a *Arena) tlabIndex(t *localTLAB) int {
	return int((uintptr(unsafe.Pointer(t)) - uintptr(unsafe.Pointer(&a.tlabs[0]))) / unsafe.Sizeof(localTLAB{}))
}

func (a *Arena) acquireTLAB() *localTLAB {
	n := uint64(len(a.tlabs))
	if n == 0 {
		return nil
	}
	var anchor byte
	h := uint64(uintptr(unsafe.Pointer(&anchor))) >> 11
	h ^= h >> 16
	h *= 0x9e3779b97f4a7c15
	start := (h >> 32) % n
	probes := min(uint64(tlabProbeCount), n)
	for i := uint64(0); i < probes; i++ {
		t := &a.tlabs[(start+i)%n]
		if t.inUse.CompareAndSwap(false, true) {
			return t
		}
	}
	if n <= probes {
		return nil
	}
	cur := a.tlabHint.Add(1)
	fallback := min(uint64(tlabProbeCount*2), n)
	for i := uint64(0); i < fallback; i++ {
		t := &a.tlabs[(cur+i)%n]
		if t.inUse.CompareAndSwap(false, true) {
			return t
		}
	}
	return nil
}

func (a *Arena) releaseTLAB(t *localTLAB) {
	if t != nil {
		t.inUse.Store(false)
	}
}

// popTLABCacheHead pops a non-zero head from c if its region is not evacuating.
// Kept small and call-free so Go's inliner embeds it directly into Alloc.
func (a *Arena) popTLABCacheHead(c *tlabFreeCache, class int, head uint64) uint64 {
	hOff := head - HeaderSize
	if a.watermark != 0 && a.regions[hOff/RegionSize].evacuate.Load() != 0 {
		return 0
	}
	h := (*blockHeader)(a.ptr(hOff))
	c.heads[class] = h.NextFree
	c.counts[class]--
	h.NextFree = 0
	if sz := atomic.LoadUint64(&h.Size); sz&blockFreeFlag != 0 {
		atomic.StoreUint64(&h.Size, sz&^blockFreeFlag)
	}
	return head
}

func (a *Arena) popFromTLABCacheSlot(tIdx, class int) uint64 {
	c := &a.tlabCaches[tIdx]
	head := c.heads[class]
	if head == 0 {
		return 0
	}
	if popped := a.popTLABCacheHead(c, class, head); popped != 0 {
		return popped
	}
	a.flushTLABCacheClass(tIdx, class)
	return 0
}

func (a *Arena) refillTLABCache(tIdx, class int) uint64 {
	batch, _ := tlabCacheLimits(class)
	if head, _, n := a.tryPopClassBatch(class, batch); n != 0 {
		h := (*blockHeader)(a.ptr(head - HeaderSize))
		if n > 1 {
			c := &a.tlabCaches[tIdx]
			c.heads[class] = h.NextFree
			c.counts[class] = uint16(n - 1)
		}
		h.NextFree = 0
		return head
	}
	return 0
}

func (a *Arena) tryPopTLABCache(class int) uint64 {
	if t := a.acquireTLAB(); t != nil {
		head := a.popFromTLABCacheSlot(a.tlabIndex(t), class)
		a.releaseTLAB(t)
		if head != 0 {
			return head
		}
	}
	for i := range a.tlabs {
		t := &a.tlabs[i]
		if !t.inUse.CompareAndSwap(false, true) {
			continue
		}
		head := a.popFromTLABCacheSlot(i, class)
		t.inUse.Store(false)
		if head != 0 {
			return head
		}
	}
	return 0
}

func (a *Arena) detachHalfTLABCache(tlabIdx, class int, keep uint16, base unsafe.Pointer) uint64 {
	c := &a.tlabCaches[tlabIdx]
	cur := c.heads[class]
	if cur == 0 {
		c.counts[class] = 0
		return 0
	}
	var split *blockHeader
	kept := uint16(1)
	for kept < keep {
		split = (*blockHeader)(unsafe.Add(base, uintptr(cur-HeaderSize)))
		if split.NextFree == 0 {
			c.counts[class] = kept
			return 0
		}
		cur = split.NextFree
		kept++
	}
	split = (*blockHeader)(unsafe.Add(base, uintptr(cur-HeaderSize)))
	flushHead := split.NextFree
	split.NextFree = 0
	c.counts[class] = kept
	return flushHead
}

func (a *Arena) freeCachedChain(head uint64, base unsafe.Pointer, locked bool) {
	for off := head; off != 0; {
		h := (*blockHeader)(unsafe.Add(base, uintptr(off-HeaderSize)))
		next := h.NextFree
		h.NextFree = 0
		raw := atomic.LoadUint64(&h.Size)
		size := raw &^ blockFreeFlag
		if raw&blockFreeFlag == 0 {
			atomic.StoreUint64(&h.Size, size|blockFreeFlag)
		}
		a.freeToRegion(off, (off-HeaderSize)/RegionSize, size, h, locked)
		off = next
	}
}

func (a *Arena) flushTLABCacheClass(tlabIdx, class int) {
	c := &a.tlabCaches[tlabIdx]
	head := c.heads[class]
	if head == 0 {
		return
	}
	c.heads[class] = 0
	c.counts[class] = 0
	a.freeCachedChain(head, unsafe.Pointer(a.basePtr.Load()), false)
}

func (a *Arena) flushTLABCache(tlabIdx int)       { a.flushTLABCacheMode(tlabIdx, false) }
func (a *Arena) flushTLABCacheLocked(tlabIdx int) { a.flushTLABCacheMode(tlabIdx, true) }

func (a *Arena) flushTLABCacheMode(tlabIdx int, locked bool) {
	c := &a.tlabCaches[tlabIdx]
	base := unsafe.Pointer(a.basePtr.Load())
	for class := range c.heads {
		head := c.heads[class]
		if head == 0 {
			continue
		}
		c.heads[class] = 0
		c.counts[class] = 0
		a.freeCachedChain(head, base, locked)
	}
}

func (a *Arena) carveTLABRemainder(idx, off, rem uint64) {
	r := &a.regions[idx]
	maxClass := smallClassCount - 1
	if a.mode.Load()&modeNonMoving != 0 {
		maxClass = SizeClassCount - 1
	}
	for rem >= sizeClasses[0] && r.evacuate.Load() == 0 {
		class := -1
		for c := maxClass; c >= 0; c-- {
			if sizeClasses[c] <= rem {
				class = c
				break
			}
		}
		if class < 0 {
			break
		}
		sz := sizeClasses[class]
		h := (*blockHeader)(a.ptr(off))
		atomic.StoreUint64(&h.Size, sz|blockFreeFlag)
		a.pushFreeBlock(idx, class, off+HeaderSize, h)
		off += sz
		rem -= sz
	}
}

func (a *Arena) refundTLAB(t *localTLAB)       { a.refundTLABMode(t, false) }
func (a *Arena) refundTLABLocked(t *localTLAB) { a.refundTLABMode(t, true) }

func (a *Arena) refundTLABMode(t *localTLAB, locked bool) {
	if t.offset == 0 {
		return
	}
	off, rem, pending, idx := t.offset, uint64(t.rem), uint64(t.resPending), t.regionIdx
	t.offset, t.rem, t.resPending = 0, 0, 0
	a.tlabReserved[idx].v.Add(-int64(rem + pending))
	r := &a.regions[idx]
	if rem > 0 && atomic.LoadUint64(&r.cursor) == off+rem {
		if !locked {
			a.reserveMu.Lock()
		}
		if a.meta != nil && r.flags&(regionReusable|regionPurging) == 0 && atomic.LoadUint64(&r.cursor) == off+rem {
			atomic.StoreUint64(&r.cursor, off)
			rem = 0
		}
		if !locked {
			a.reserveMu.Unlock()
		}
	}
	if rem >= sizeClasses[0] {
		a.carveTLABRemainder(idx, off, rem)
	}
	if a.tlabPins[idx].Add(-1) == 0 && r.active() == 0 {
		if locked {
			a.recycleRegionLocked(idx)
		} else {
			a.recycleRegion(idx)
		}
	}
}

func (a *Arena) drainIdleTLABs()       { a.drainIdleTLABsMode(false) }
func (a *Arena) drainIdleTLABsLocked() { a.drainIdleTLABsMode(true) }

func (a *Arena) drainIdleTLABsMode(locked bool) {
	for i := range a.tlabs {
		t := &a.tlabs[i]
		if t.inUse.CompareAndSwap(false, true) {
			a.flushTLABCacheMode(i, locked)
			a.refundTLABMode(t, locked)
			t.inUse.Store(false)
		}
	}
}
