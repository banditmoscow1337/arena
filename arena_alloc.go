//go:build unix

package arena

import (
	"errors"
	"sync/atomic"
	"unsafe"
)

// Alloc returns an eight-byte-aligned payload offset, or (0, nil) for size == 0.
// Reused memory is dirty. A request may be rounded up to a size class.
func (a *Arena) Alloc(size uint64) (uint64, error) {
	if size == 0 {
		return 0, nil
	}
	if a.closed.Load() {
		return 0, ErrClosed
	}
	bsz, err := blockSize(size)
	if err != nil {
		return 0, err
	}
	class, total := a.sizeClassFor(bsz)
	if total > tlabChunkSize/2 {
		if a.fd == -1 && class >= 0 && class < tlabCacheClasses {
			if t := a.acquireTLAB(); t != nil {
				tIdx := a.tlabIndex(t)
				c := &a.tlabCaches[tIdx]
				if head := c.heads[class]; head != 0 {
					if popped := a.popTLABCacheHead(c, class, head); popped != 0 {
						a.releaseTLAB(t)
						return popped, nil
					}
					a.flushTLABCacheClass(tIdx, class)
				}
				if a.classGen[class].free.Load() != a.classGen[class].empty.Load() {
					if head := a.refillTLABCache(tIdx, class); head != 0 {
						a.releaseTLAB(t)
						return head, nil
					}
				}
				a.releaseTLAB(t)
				return a.allocDirect(total)
			}
		}
		if head := a.tryPopClass(class); head != 0 {
			return head, nil
		}
		return a.allocDirect(total)
	}
	t := a.acquireTLAB()
	if t == nil {
		if head := a.tryPopClass(class); head != 0 {
			return head, nil
		}
		return a.allocDirect(total)
	}
	if a.fd == -1 && class >= 0 && class < tlabCacheClasses {
		tIdx := a.tlabIndex(t)
		c := &a.tlabCaches[tIdx]
		if head := c.heads[class]; head != 0 {
			if popped := a.popTLABCacheHead(c, class, head); popped != 0 {
				a.releaseTLAB(t)
				return popped, nil
			}
			a.flushTLABCacheClass(tIdx, class)
		}
		if a.classGen[class].free.Load() != a.classGen[class].empty.Load() {
			if head := a.refillTLABCache(tIdx, class); head != 0 {
				a.releaseTLAB(t)
				return head, nil
			}
		}
	} else if head := a.tryPopClass(class); head != 0 {
		a.releaseTLAB(t)
		return head, nil
	}
	if uint64(t.rem) < total || (t.offset != 0 && a.watermark > 0 && a.regions[t.regionIdx].evacuate.Load() != 0) {
		a.refundTLAB(t)
		off, rerr := a.tryReserveTLAB(tlabChunkSize)
		if errors.Is(rerr, ErrClosed) {
			a.releaseTLAB(t)
			return 0, ErrClosed
		}
		if off == 0 {
			a.flushTLABCache(a.tlabIndex(t))
			a.drainIdleTLABs()
			off, rerr = a.tryReserveTLAB(tlabChunkSize)
			if errors.Is(rerr, ErrClosed) {
				a.releaseTLAB(t)
				return 0, ErrClosed
			}
		}
		// A partial region may fit this block without fitting a whole TLAB.
		if off == 0 {
			a.releaseTLAB(t)
			return a.allocDirect(total)
		}
		t.offset = off
		t.rem = tlabChunkSize
		t.regionIdx = t.offset / RegionSize
	}
	r := &a.regions[t.regionIdx]
	if n, _ := r.addAccounting(1, int32(total)); n <= 0 {
		r.addAccounting(-1, -int32(total))
		a.releaseTLAB(t)
		panic("arena: active count overflow")
	}
	off := t.offset
	h := (*blockHeader)(a.ptr(off))
	h.Size, h.NextFree = total, 0
	t.offset += total
	t.rem -= uint32(total)
	t.resPending += uint32(total)
	if t.resPending >= tlabReserveFlush {
		a.tlabReserved[t.regionIdx].v.Add(-int64(t.resPending))
		t.resPending = 0
	}
	if uint64(t.rem) < sizeClasses[0] {
		a.refundTLAB(t)
	}
	a.releaseTLAB(t)
	return off + HeaderSize, nil
}

// AllocZeroed clears the requested payload bytes, including on a free-list hit.
func (a *Arena) AllocZeroed(size uint64) (uint64, error) {
	off, err := a.Alloc(size)
	if err != nil || off == 0 {
		return off, err
	}
	clear(unsafe.Slice((*byte)(a.ptr(off)), int(size)))
	return off, nil
}

// AllocDense bypasses the TLAB but still reuses blocks and rounds to a class.
func (a *Arena) AllocDense(size uint64) (uint64, error) {
	if size == 0 {
		return 0, nil
	}
	if a.closed.Load() {
		return 0, ErrClosed
	}
	bsz, err := blockSize(size)
	if err != nil {
		return 0, err
	}
	class, total := a.sizeClassFor(bsz)
	if a.fd == -1 && class >= 0 && class < tlabCacheClasses {
		if head := a.tryPopTLABCache(class); head != 0 {
			return head, nil
		}
	}
	if head := a.tryPopClass(class); head != 0 {
		return head, nil
	}
	return a.allocDirect(total)
}

func (a *Arena) allocDirect(total uint64) (uint64, error) {
	off, err := a.reserve(total, 1)
	if err != nil {
		return 0, err
	}
	h := (*blockHeader)(a.ptr(off))
	h.Size, h.NextFree = total, 0
	return off + HeaderSize, nil
}

// AllocBatch reserves one exact-sized payload with count claims. The caller must
// return count-1 extra claims with AddActiveCount before the single final Free.
// To carve independent blocks with their own headers, use AllocChunk instead.
func (a *Arena) AllocBatch(size uint64, count int32) (uint64, error) {
	if size == 0 {
		return 0, nil
	}
	bsz, err := blockSize(size)
	if err != nil {
		return 0, err
	}
	off, err := a.reserve(bsz, count)
	if err != nil {
		return 0, err
	}
	h := (*blockHeader)(a.ptr(off))
	h.Size, h.NextFree = bsz, 0
	return off + HeaderSize, nil
}

// AllocChunk reserves raw bytes for caller-carved blocks, including their headers.
// Initialize each carved block with InitChunkBlock so blocks cover the charged bytes
// (size rounded up to a multiple of 8) exactly; count is their total claim count.
func (a *Arena) AllocChunk(size uint64, count int32) (uint64, error) {
	if size == 0 || size > RegionSize || count <= 0 {
		return 0, ErrInvalidSize
	}
	return a.reserve((size+7)&^uint64(7), count)
}

// InitChunkBlock initializes a block header at rawOffset inside a reservation
// returned by AllocChunk and returns the corresponding payload offset
// (rawOffset + HeaderSize). totalSize must include HeaderSize, be a multiple
// of 8, and fit within the block's region.
func (a *Arena) InitChunkBlock(rawOffset, totalSize uint64) uint64 {
	base := unsafe.Pointer(a.basePtr.Load())
	if base == nil || rawOffset < a.dataStart || rawOffset >= a.size || rawOffset&7 != 0 {
		panic("arena: invalid chunk block offset")
	}
	if totalSize < HeaderSize || totalSize&7 != 0 || totalSize > a.regionEnd(rawOffset/RegionSize)-rawOffset {
		panic("arena: invalid chunk block size")
	}
	h := (*blockHeader)(unsafe.Add(base, uintptr(rawOffset)))
	h.Size, h.NextFree = totalSize, 0
	return rawOffset + HeaderSize
}

// AddActiveCount changes only claims, not charged bytes, for an owned reservation.
// It must not surrender a claim still used by a reader or an unfinished allocator.
func (a *Arena) AddActiveCount(offset uint64, delta int32) {
	if offset == 0 || delta == 0 {
		return
	}
	idx := a.payloadRegionIdx(offset)
	r := &a.regions[idx]
	a.enterRegion(idx)
	n, ok := r.addActiveChecked(delta)
	a.leaveRegion(idx)
	if !ok {
		panic("arena: active count overflow")
	}
	if n < 0 {
		panic("arena: negative claim count")
	}
}

// Free releases an owned block. No reader may retain its payload. An empty region
// becomes reusable immediately. NonMoving defers physical page release to Trim.
func (a *Arena) Free(offset uint64) {
	if offset == 0 {
		return
	}
	base := unsafe.Pointer(a.basePtr.Load())
	if !a.isValidPayloadOffset(base, offset) {
		panic("arena: invalid payload offset")
	}
	idx := (offset - HeaderSize) / RegionSize
	h := (*blockHeader)(unsafe.Add(base, uintptr(offset-HeaderSize)))
	size := atomic.OrUint64(&h.Size, blockFreeFlag)
	if size&blockFreeFlag != 0 {
		panic("arena: double free")
	}
	class, rounded := a.sizeClassFor(size)
	if a.fd == -1 && class >= 0 && class < tlabCacheClasses && rounded == size && (a.watermark == 0 || a.regions[idx].evacuate.Load() == 0) {
		if t := a.acquireTLAB(); t != nil {
			tIdx := a.tlabIndex(t)
			c := &a.tlabCaches[tIdx]
			batch, maxCount := tlabCacheLimits(class)
			var flushHead uint64
			if c.counts[class] >= maxCount {
				flushHead = a.detachHalfTLABCache(tIdx, class, uint16(batch), base)
			}
			h.NextFree = c.heads[class]
			c.heads[class] = offset
			c.counts[class]++
			a.releaseTLAB(t)
			if flushHead != 0 {
				a.freeCachedChain(flushHead, base, false)
			}
			return
		}
	}
	a.freeToRegion(offset, idx, size, h, false)
}

func (a *Arena) freeToRegion(offset, idx, size uint64, h *blockHeader, locked bool) {
	r := &a.regions[idx]
	_, live := r.addAccounting(0, -int32(size))
	if !locked && a.watermark > 0 && live > 0 && live < a.watermark {
		start := a.regionStart(idx)
		cursor := atomic.LoadUint64(&r.cursor)
		consumed := int64(cursor-start) - a.tlabReserved[idx].v.Load()
		if consumed > (RegionSize*2)/5 && r.evacuate.CompareAndSwap(0, 1) {
			a.retireCurrentRegion(idx)
			a.clearRegionIndex(idx)
		}
	}
	class, rounded := a.sizeClassFor(size)
	if class != -1 && rounded == size && (a.watermark == 0 || r.evacuate.Load() == 0) {
		a.pushFreeBlock(idx, class, offset, h)
	}
	// This block's claim protects its header until its free-list update is done.
	if n, _ := r.addAccounting(-1, 0); n == 0 && a.tlabPins[idx].Load() == 0 {
		if locked {
			a.recycleRegionLocked(idx)
		} else {
			a.recycleRegion(idx)
		}
	}
}

// NeedsEvacuation is a relocation hint; the allocator never moves live objects.
// NonMoving arenas never set this hint.
func (a *Arena) NeedsEvacuation(offset uint64) bool {
	if a.closed.Load() || a.BasePtr() == nil || offset < a.dataStart+HeaderSize || offset >= a.size {
		return false
	}
	return a.regions[(offset-HeaderSize)/RegionSize].evacuate.Load() != 0
}
