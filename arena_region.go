//go:build unix

package arena

import (
	"errors"
	"math"
	"slices"
	"sync"
	"sync/atomic"
)

// freeHeads store pure uint64 payload offsets protected by Arena.headLocks.
// Region leases live in Arena.regionLocks. Hot counters, slow-path fields, and
// freeHeads are separated onto distinct 128-byte cache lines to eliminate false sharing.
type region struct {
	accounting atomic.Uint64 // high 32 bits: int32(activeCount), low 32 bits: uint32(liveBytes)
	evacuate   atomic.Uint32
	_          [regionCacheLineBytes - 12]byte

	cursor   uint64
	nextFree uint64
	flags    uint32
	_        [regionCacheLineBytes - 20]byte

	freeHeads [SizeClassCount]uint64
	_         [2*regionCacheLineBytes - SizeClassCount*8]byte
}

func (r *region) active() int32 { return int32(r.accounting.Load() >> 32) }
func (r *region) live() int32   { return int32(uint32(r.accounting.Load())) }

func (r *region) loadAccounting() (int32, int32) {
	v := r.accounting.Load()
	return int32(v >> 32), int32(uint32(v))
}

// addAccounting atomically adjusts packed (activeCount<<32 | liveBytes).
// Sign-extending liveDelta to int64 places -1 in the upper 32 bits when liveDelta < 0;
// as long as liveBytes+liveDelta >= 0, the carry out of bit 31 cancels that borrow.
func (r *region) addAccounting(activeDelta, liveDelta int32) (int32, int32) {
	delta := (uint64(uint32(activeDelta)) << 32) + uint64(int64(liveDelta))
	v := r.accounting.Add(delta)
	return int32(v >> 32), int32(uint32(v))
}

func (r *region) addActiveChecked(delta int32) (int32, bool) {
	for {
		cur := r.accounting.Load()
		curActive := int32(cur >> 32)
		nextActive := int64(curActive) + int64(delta)
		if nextActive > math.MaxInt32 || nextActive < math.MinInt32 {
			return curActive, false
		}
		next := (uint64(uint32(int32(nextActive))) << 32) | (cur & 0xffffffff)
		if r.accounting.CompareAndSwap(cur, next) {
			return int32(nextActive), true
		}
	}
}

func (r *region) addAccountingChecked(activeDelta, liveDelta int32) (int32, int32, bool) {
	for {
		cur := r.accounting.Load()
		curActive := int32(cur >> 32)
		curLive := int32(uint32(cur))
		nextActive := int64(curActive) + int64(activeDelta)
		nextLive := int64(curLive) + int64(liveDelta)
		if nextActive > math.MaxInt32 || nextActive < math.MinInt32 || nextLive > math.MaxInt32 || nextLive < math.MinInt32 {
			return curActive, curLive, false
		}
		next := (uint64(uint32(int32(nextActive))) << 32) | uint64(uint32(int32(nextLive)))
		if r.accounting.CompareAndSwap(cur, next) {
			return int32(nextActive), int32(nextLive), true
		}
	}
}

func (a *Arena) regionStart(idx uint64) uint64 { return max(idx*RegionSize, a.dataStart) }
func (a *Arena) regionEnd(idx uint64) uint64   { return min((idx+1)*RegionSize, a.size) &^ uint64(7) }

func (a *Arena) headLock(idx uint64, class int) *sync.Mutex {
	return &a.headLocks[(idx*31+uint64(class))&(headLockShards-1)].mu
}

func (a *Arena) enterRegion(idx uint64) {
	a.regionLocks[idx].mu.RLock()
}

func (a *Arena) leaveRegion(idx uint64) {
	r := &a.regions[idx]
	a.regionLocks[idx].mu.RUnlock()
	if r.active() == 0 && a.tlabPins[idx].Load() == 0 && !a.closed.Load() {
		a.recycleRegion(idx)
	}
}

func (a *Arena) reserve(size uint64, count int32) (uint64, error) {
	if size == 0 || size > RegionSize || count <= 0 {
		return 0, ErrInvalidSize
	}
	if off, err := a.tryReserve(size, count); off != 0 || errors.Is(err, ErrClosed) {
		return off, err
	}
	// Reclaim idle TLAB reservations before reporting OOM; do not invalidate an in-use TLAB.
	a.drainIdleTLABs()
	if off, err := a.tryReserve(size, count); off != 0 || errors.Is(err, ErrClosed) {
		return off, err
	}
	// Wait for regions currently running unlocked madvise to return to reusableHead.
	for {
		a.reserveMu.Lock()
		if a.closed.Load() || a.meta == nil {
			a.reserveMu.Unlock()
			return 0, ErrClosed
		}
		if a.purgingCount == 0 {
			a.reserveMu.Unlock()
			break
		}
		a.purgeCond.Wait()
		a.reserveMu.Unlock()
		if off, err := a.tryReserve(size, count); off != 0 || errors.Is(err, ErrClosed) {
			return off, err
		}
	}
	a.ooms.Add(1)
	return 0, ErrOutOfMemory
}

func (a *Arena) tryReserve(size uint64, count int32) (uint64, error) {
	return a.tryReserveChunk(size, count, false)
}

func (a *Arena) tryReserveTLAB(size uint64) (uint64, error) {
	return a.tryReserveChunk(size, 0, true)
}

func (a *Arena) unlinkReusableLocked(prev uint64, r *region) {
	if prev == 0 {
		a.meta.reusableHead = r.nextFree
	} else {
		a.regions[prev-1].nextFree = r.nextFree
	}
	if a.mode.Load()&modeNonMoving == 0 && r.flags&regionPurged == 0 && a.warmReusableCount > 0 {
		a.warmReusableCount--
	}
}

func (a *Arena) tryReserveChunk(size uint64, count int32, forTLAB bool) (uint64, error) {
	a.reserveMu.Lock()
	defer a.reserveMu.Unlock()
	if a.closed.Load() || a.meta == nil {
		return 0, ErrClosed
	}
	for {
		if ref := a.meta.currentRegion; ref != 0 {
			idx := ref - 1
			r := &a.regions[idx]
			if r.evacuate.Load() != 0 {
				a.meta.currentRegion = 0
			} else if r.cursor+size <= a.regionEnd(idx) {
				a.regionLocks[idx].mu.RLock()
				if r.evacuate.Load() != 0 {
					a.meta.currentRegion = 0
					a.regionLocks[idx].mu.RUnlock()
				} else {
					if forTLAB {
						a.tlabPins[idx].Add(1)
						a.tlabReserved[idx].v.Add(int64(size))
					} else {
						if _, _, ok := r.addAccountingChecked(count, int32(size)); !ok {
							a.regionLocks[idx].mu.RUnlock()
							panic("arena: active count overflow")
						}
					}
					off := r.cursor
					atomic.StoreUint64(&r.cursor, r.cursor+size)
					if r.cursor > atomic.LoadUint64(&a.meta.bumpOffset) {
						atomic.StoreUint64(&a.meta.bumpOffset, r.cursor)
					}
					// A positive claim count or TLAB pin prevents a reset; no recursive reserveMu.
					a.regionLocks[idx].mu.RUnlock()
					return off, nil
				}
			}
		}
		// Empty regions are intrusive-list entries, not Go heap allocations.
		prev := uint64(0)
		selected := false
		for ref := a.meta.reusableHead; ref != 0; {
			idx := ref - 1
			r := &a.regions[idx]
			if a.regionEnd(idx)-a.regionStart(idx) >= size {
				a.unlinkReusableLocked(prev, r)
				r.nextFree, r.flags = 0, 0
				a.meta.currentRegion = ref
				a.regionReuses.Add(1)
				selected = true
				break
			}
			prev, ref = ref, r.nextFree
		}
		if selected {
			continue
		}
		if a.meta.nextRegion == uint64(len(a.regions)) {
			return 0, ErrOutOfMemory
		}
		idx := a.meta.nextRegion
		a.meta.nextRegion++
		r := &a.regions[idx]
		atomic.StoreUint64(&r.cursor, a.regionStart(idx))
		if a.meta.nextRegion > indexedRegionThreshold && a.mode.Load()&modeIndexReady == 0 {
			a.enableIndexLocked()
		}
		if a.regionEnd(idx)-r.cursor < size {
			r.flags, r.nextFree = regionReusable, a.meta.reusableHead
			a.meta.reusableHead = idx + 1
			continue
		}
		a.meta.currentRegion = idx + 1
	}
}

func (a *Arena) retireCurrentRegion(idx uint64) {
	a.reserveMu.Lock()
	if !a.closed.Load() && a.meta != nil && a.meta.currentRegion == idx+1 {
		a.meta.currentRegion = 0
	}
	a.reserveMu.Unlock()
}

func (a *Arena) resetEmptyRegionLocked(idx uint64) bool {
	if a.meta == nil {
		return false
	}
	r := &a.regions[idx]
	if r.flags&(regionReusable|regionPurging) != 0 || r.active() != 0 || a.tlabPins[idx].Load() != 0 || !a.regionLocks[idx].mu.TryLock() {
		return false
	}
	if r.active() != 0 || a.tlabPins[idx].Load() != 0 {
		a.regionLocks[idx].mu.Unlock()
		return false
	}
	for class := range r.freeHeads {
		if atomic.LoadUint64(&r.freeHeads[class]) != 0 {
			atomic.StoreUint64(&r.freeHeads[class], 0)
		}
		if a.mode.Load()&modeIndexTracking != 0 {
			a.clearAvailable(class, idx)
		}
	}
	r.accounting.Store(0)
	r.evacuate.Store(0)
	atomic.StoreUint64(&r.cursor, a.regionStart(idx))
	if a.meta.currentRegion == idx+1 {
		a.meta.currentRegion = 0
	}
	a.regionLocks[idx].mu.Unlock()
	return true
}

func (a *Arena) finishRegionPurge(idx uint64, err error) {
	a.reserveMu.Lock()
	a.purgingCount--
	if a.meta != nil {
		r := &a.regions[idx]
		flags := regionReusable
		if err == nil {
			flags |= regionPurged
		}
		r.flags, r.nextFree = flags, a.meta.reusableHead
		a.meta.reusableHead = idx + 1
	}
	a.purgeCond.Broadcast()
	a.reserveMu.Unlock()
}

func (a *Arena) recycleRegion(idx uint64) {
	r := &a.regions[idx]
	if r.active() != 0 || a.tlabPins[idx].Load() != 0 {
		return
	}
	a.reserveMu.Lock()
	if a.closed.Load() || !a.resetEmptyRegionLocked(idx) {
		a.reserveMu.Unlock()
		return
	}
	if a.mode.Load()&modeNonMoving != 0 {
		r.flags, r.nextFree = regionReusable, a.meta.reusableHead
		a.meta.reusableHead = idx + 1
		a.reserveMu.Unlock()
		return
	}
	if a.warmReusableCount < warmReusableLimit {
		r.flags, r.nextFree = regionReusable, a.meta.reusableHead
		a.meta.reusableHead = idx + 1
		a.warmReusableCount++
		a.reserveMu.Unlock()
		return
	}
	// Detach region into regionPurging and release reserveMu before Madvise.
	r.flags, r.nextFree = regionPurging, 0
	a.purgingCount++
	a.reserveMu.Unlock()

	err := a.madviseRegion(idx)
	a.finishRegionPurge(idx, err)
}

func (a *Arena) recycleRegionLocked(idx uint64) {
	if !a.resetEmptyRegionLocked(idx) {
		return
	}
	r := &a.regions[idx]
	flags := regionReusable
	if a.mode.Load()&modeNonMoving == 0 {
		if err := a.madviseRegion(idx); err == nil {
			flags |= regionPurged
		}
	}
	r.flags, r.nextFree = flags, a.meta.reusableHead
	a.meta.reusableHead = idx + 1
}

// purgeRegion is a legacy alias for recycleRegion kept for tests.
func (a *Arena) purgeRegion(idx uint64) { a.recycleRegion(idx) }

func (a *Arena) madviseRegion(idx uint64) error {
	page := a.pageSize
	start := (a.regionStart(idx) + page - 1) &^ (page - 1)
	end := a.regionEnd(idx) &^ (page - 1)
	if start < end {
		a.purgeCalls.Add(1)
		if err := a.purgeRange(start, end); err != nil {
			a.purgeErrors.Add(1)
			return err
		}
		a.purgedBytes.Add(end - start)
	}
	return nil
}

// Trim refunds idle TLAB reservations and releases full pages of empty regions.
// It may run alongside Alloc/Free, but busy TLABs are skipped. No live object is
// moved. Run after a quiescent workload for a complete trim. Each region is
// detached from reusableHead and purged outside reserveMu so concurrent
// allocations are not blocked by madvise. A failed madvise leaves the region
// reusable and will be retried on a later Trim.
func (a *Arena) Trim() error {
	if a.closed.Load() {
		return ErrClosed
	}
	a.drainIdleTLABs()
	var firstErr error
	var failed []uint64
	for {
		a.reserveMu.Lock()
		if a.closed.Load() || a.meta == nil {
			a.reserveMu.Unlock()
			return ErrClosed
		}
		var target uint64
		found := false
		prev := uint64(0)
		for ref := a.meta.reusableHead; ref != 0; {
			idx := ref - 1
			r := &a.regions[idx]
			next := r.nextFree
			if r.flags&regionPurged == 0 && !slices.Contains(failed, idx) && a.regionLocks[idx].mu.TryLock() {
				a.unlinkReusableLocked(prev, r)
				r.flags, r.nextFree = regionPurging, 0
				a.purgingCount++
				a.regionLocks[idx].mu.Unlock()
				target = idx
				found = true
				break
			}
			prev, ref = ref, next
		}
		a.reserveMu.Unlock()
		if !found {
			return firstErr
		}
		err := a.madviseRegion(target)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			failed = append(failed, target)
		}
		a.finishRegionPurge(target, err)
	}
}
