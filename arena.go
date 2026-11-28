//go:build unix

// Arena provides a shared mmap allocator with configurable reclamation.
// Stored objects must not contain pointers into the Go heap. Allocator safety does
// not make access to payloads concurrent-safe, or protect readers after Free.
package arena

import (
	"errors"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"golang.org/x/sys/cpu"
	"golang.org/x/sys/unix"
)

var (
	// ErrOutOfMemory is returned when no region has enough free space for an allocation.
	ErrOutOfMemory = errors.New("arena: out of memory")
	// ErrInvalidSize is returned when an allocation size or batch claim count is out of bounds.
	ErrInvalidSize = errors.New("arena: invalid allocation size")
	// ErrClosed is returned when an operation is attempted on a closed arena.
	ErrClosed = errors.New("arena: closed")
)

const (
	// RegionSize is the size in bytes of each allocation region (2 MiB).
	RegionSize = 2 * 1024 * 1024
	// SizeClassCount is the number of free-list size classes tracked per region.
	SizeClassCount = 18
	// HeaderSize is the byte size of the per-block header preceding each payload.
	HeaderSize             = uint64(unsafe.Sizeof(blockHeader{}))
	tlabChunkSize          = 64 * 1024
	defaultTLABs           = 128
	arenaMagic             = uint64(0x6164706172650001) // non-moving layout
	compactArenaMagic      = uint64(0x6172656e61363402) // default compact layout, version 2
	arenaFormatVersion     = uint64(4)
	arenaByteOrderMagic    = uint64(0x0102030405060708)
	regionReusable         = uint32(1)
	regionPurged           = uint32(2)
	regionPurging          = uint32(4)
	modeNonMoving          = uint32(1)
	modeIndexTracking      = uint32(2)
	modeIndexReady         = uint32(4)
	indexedRegionThreshold = uint64(256)
	blockFreeFlag          = uint64(1) << 63
	maxBlocksPerRegion     = RegionSize / 64
	tlabProbeCount         = 4
	headLockShards         = 256
	regionCacheLineBytes   = 128
	smallClassCount        = 9
	tlabCacheClasses       = 12
	tlabMagBatch           = 16
	tlabMagMax             = 32
	tlabMagBatchLarge      = 4
	tlabMagMaxLarge        = 8
	warmReusableLimit      = 4
	tlabReserveFlush       = 4096
)

// Option configures an Arena created by New or OpenFile.
type Option func(*arenaConfig)

type arenaConfig struct {
	nonMoving     bool
	numTLABs      int
	allowRecovery bool
}

func applyOptions(opts []Option) arenaConfig {
	var cfg arenaConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// WithNonMoving disables evacuation hints and defers physical page release to Trim.
func WithNonMoving() Option {
	return func(c *arenaConfig) { c.nonMoving = true }
}

// WithNumTLABs overrides the fixed TLAB pool size.
func WithNumTLABs(n int) Option {
	return func(c *arenaConfig) { c.numTLABs = n }
}

// WithAllowRecovery permits reopening a file-backed arena after an unclean shutdown
// by sanitizing freelists and rebuilding availability indexes.
func WithAllowRecovery() Option {
	return func(c *arenaConfig) { c.allowRecovery = true }
}

// Arena owns the mapping. Its small Go control objects stay GC-visible; payloads,
// region metadata, free-list heads and availability bitmaps live in the mapping.
// Close and opening an existing mapping require exclusive ownership. Concurrent
// mappings of the same file are unsupported; reopening a file-backed arena after
// an unclean shutdown requires WithAllowRecovery.
type Arena struct {
	// Hot read-only / rarely-mutated fields kept off contended cache lines.
	mode         atomic.Uint32
	watermark    int32
	closed       atomic.Bool
	basePtr      atomic.Pointer[byte]
	fd           int
	size         uint64
	dataStart    uint64
	pageSize     uint64
	meta         *arenaMeta
	regions      []region
	freeMasks    []uint64
	maskWords    int
	regionLocks  []paddedRWMutex
	tlabs        []localTLAB
	tlabCaches   []tlabFreeCache
	tlabPins     []atomic.Int32
	tlabReserved []paddedInt64
	_            cpu.CacheLinePad

	reserveMu         sync.Mutex // slow reservation/reclamation path only
	purgingCount      int        // protected by reserveMu
	warmReusableCount int        // protected by reserveMu
	purgeCond         *sync.Cond
	_                 cpu.CacheLinePad

	tlabHint atomic.Uint64
	_        cpu.CacheLinePad

	headLocks    [headLockShards]paddedMutex
	classGen     [SizeClassCount]paddedClassGen
	regionReuses atomic.Uint64
	purgeCalls   atomic.Uint64
	purgedBytes  atomic.Uint64
	purgeErrors  atomic.Uint64
	ooms         atomic.Uint64
}

// Fixed-size, pointer-free on all supported architectures. All fields except
// bumpOffset are protected by reserveMu after construction. bumpOffset is a
// monotonic high-water mark, not the allocation cursor.
type arenaMeta struct {
	magic, mappingSize, bumpOffset, dataStart            uint64
	currentRegion, nextRegion, reusableHead, regionCount uint64
	formatVersion                                        uint64
	byteOrderMagic                                       uint64
	pageSize                                             uint64
	regionStructSize                                     uint64
	dirtyFlag                                            uint64
	_                                                    [24]byte
}

type paddedMutex struct {
	mu sync.Mutex
	_  cpu.CacheLinePad
}

type paddedRWMutex struct {
	mu sync.RWMutex
	_  cpu.CacheLinePad
}

type paddedClassGen struct {
	free  atomic.Uint64
	empty atomic.Uint64
	_     cpu.CacheLinePad
}

type paddedInt64 struct {
	v atomic.Int64
	_ cpu.CacheLinePad
}

// blockHeader precedes a payload. Size includes this header. NextFree is valid
// only on free blocks, or on an owned chain returned by popBatch.
type blockHeader struct {
	Size, NextFree uint64
}

// New creates an anonymous memory-mapped arena of size bytes.
func New(size uint64, opts ...Option) (*Arena, error) {
	return openArena(size, -1, applyOptions(opts))
}

// OpenFile maps an existing backing file f of at least size bytes. The file must
// be zero-filled or use this exact arena format. An exclusive flock is held
// until Close. Callers are responsible for retaining their root offsets.
func OpenFile(f *os.File, size uint64, opts ...Option) (*Arena, error) {
	if f == nil {
		return nil, errors.New("arena: nil backing file")
	}
	a, err := openArena(size, int(f.Fd()), applyOptions(opts))
	runtime.KeepAlive(f)
	return a, err
}

func openArena(size uint64, fd int, cfg arenaConfig) (*Arena, error) {
	magic := compactArenaMagic
	if cfg.nonMoving {
		magic = arenaMagic
	}
	if size > uint64(int(^uint(0)>>1)) {
		return nil, errors.New("arena: mapping exceeds int")
	}
	count := (size + RegionSize - 1) / RegionSize
	words := (count + 63) / 64
	masksStart := uint64(unsafe.Sizeof(arenaMeta{})) + count*uint64(unsafe.Sizeof(region{}))
	dataStart := (masksStart + SizeClassCount*words*8 + 7) &^ uint64(7)
	if size < dataStart+64 {
		return nil, errors.New("arena: mapping cannot hold metadata and a block")
	}
	flags := unix.MAP_PRIVATE | unix.MAP_ANON
	dupFd := -1
	releaseFD := func() {
		if dupFd != -1 {
			_ = unix.Flock(dupFd, unix.LOCK_UN)
			_ = unix.Close(dupFd)
			dupFd = -1
		}
	}
	if fd != -1 {
		var err error
		dupFd, err = unix.Dup(fd)
		if err != nil {
			return nil, err
		}
		unix.CloseOnExec(dupFd)
		if err := unix.Flock(dupFd, unix.LOCK_EX|unix.LOCK_NB); err != nil {
			_ = unix.Close(dupFd)
			if errors.Is(err, unix.EWOULDBLOCK) || errors.Is(err, unix.EAGAIN) {
				return nil, errors.New("arena: backing file is already locked")
			}
			return nil, err
		}
		var st unix.Stat_t
		if err := unix.Fstat(dupFd, &st); err != nil {
			releaseFD()
			return nil, err
		}
		if st.Size < 0 || uint64(st.Size) < size {
			releaseFD()
			return nil, errors.New("arena: backing file is too small")
		}
		flags = unix.MAP_SHARED
	}
	b, err := unix.Mmap(dupFd, 0, int(size), unix.PROT_READ|unix.PROT_WRITE, flags)
	if err != nil {
		releaseFD()
		return nil, err
	}
	threshold := int32(0)
	if !cfg.nonMoving {
		threshold = (RegionSize*2 + 4) / 5 // ceil(40%); zero disables hints
	}
	tlabCount := max(runtime.GOMAXPROCS(0)*2, defaultTLABs)
	if cfg.numTLABs > 0 {
		tlabCount = cfg.numTLABs
	}
	pageSize := uint64(unix.Getpagesize())
	a := &Arena{
		fd:           dupFd,
		watermark:    threshold,
		size:         size,
		dataStart:    dataStart,
		pageSize:     pageSize,
		maskWords:    int(words),
		regionLocks:  make([]paddedRWMutex, count),
		tlabs:        make([]localTLAB, tlabCount),
		tlabCaches:   make([]tlabFreeCache, tlabCount),
		tlabPins:     make([]atomic.Int32, count),
		tlabReserved: make([]paddedInt64, count),
	}
	a.purgeCond = sync.NewCond(&a.reserveMu)
	a.basePtr.Store(&b[0])
	if cfg.nonMoving {
		a.mode.Store(modeNonMoving)
	}
	base := unsafe.Pointer(&b[0])
	a.meta = (*arenaMeta)(base)
	a.regions = unsafe.Slice((*region)(unsafe.Add(base, unsafe.Sizeof(arenaMeta{}))), int(count))
	a.freeMasks = unsafe.Slice((*uint64)(unsafe.Add(base, masksStart)), int(words)*SizeClassCount)
	regionStructSize := uint64(unsafe.Sizeof(region{}))
	if a.meta.magic == 0 && a.meta.mappingSize == 0 && a.meta.bumpOffset == 0 {
		// Anonymous mappings are already zero-filled; preserve lazy metadata pages.
		// A new backing file must have fully zeroed metadata.
		if dupFd != -1 {
			for _, v := range b[:dataStart] {
				if v != 0 {
					_ = unix.Munmap(b)
					releaseFD()
					return nil, errors.New("arena: nonzero uninitialized metadata")
				}
			}
		}
		a.meta.magic = magic
		a.meta.mappingSize = size
		a.meta.bumpOffset = dataStart
		a.meta.dataStart = dataStart
		a.meta.regionCount = count
		a.meta.nextRegion = dataStart / RegionSize
		a.meta.formatVersion = arenaFormatVersion
		a.meta.byteOrderMagic = arenaByteOrderMagic
		a.meta.pageSize = pageSize
		a.meta.regionStructSize = regionStructSize
		if dupFd != -1 {
			atomic.StoreUint64(&a.meta.dirtyFlag, 1)
		}
	} else if a.meta.magic != magic || a.meta.mappingSize != size ||
		a.meta.dataStart != dataStart || a.meta.regionCount != count ||
		a.meta.formatVersion != arenaFormatVersion ||
		a.meta.byteOrderMagic != arenaByteOrderMagic ||
		a.meta.pageSize != pageSize ||
		a.meta.regionStructSize != regionStructSize ||
		a.meta.bumpOffset < dataStart || a.meta.bumpOffset > size ||
		a.meta.nextRegion < dataStart/RegionSize || a.meta.nextRegion > count ||
		a.meta.currentRegion > count || a.meta.reusableHead > count {
		_ = unix.Munmap(b)
		releaseFD()
		return nil, errors.New("arena: incompatible or invalid mapping metadata")
	} else {
		if atomic.LoadUint64(&a.meta.dirtyFlag) != 0 {
			if !cfg.allowRecovery {
				_ = unix.Munmap(b)
				releaseFD()
				return nil, errors.New("arena: unclean shutdown detected")
			}
			a.recoverMappingLocked()
		}
		if dupFd != -1 {
			atomic.StoreUint64(&a.meta.dirtyFlag, 1)
		}
		for class := 0; class < SizeClassCount; class++ {
			a.classGen[class].free.Store(1)
		}
	}
	if cfg.nonMoving || a.meta.nextRegion > indexedRegionThreshold {
		a.enableIndexLocked()
	}
	return a, nil
}

// recoverMappingLocked sanitizes region state and freelists after an unclean shutdown.
func (a *Arena) recoverMappingLocked() {
	a.meta.reusableHead = 0
	a.warmReusableCount = 0
	for idx := a.dataStart / RegionSize; idx < a.meta.nextRegion; idx++ {
		r := &a.regions[idx]
		if r.flags&regionPurging != 0 {
			r.flags = regionReusable
		}
		if r.flags&regionReusable != 0 {
			r.nextFree = a.meta.reusableHead
			a.meta.reusableHead = idx + 1
			continue
		}
		for class := range r.freeHeads {
			head := atomic.LoadUint64(&r.freeHeads[class])
			var prev *blockHeader
			for off, n := head, uint64(0); off != 0; n++ {
				invalid := n >= maxBlocksPerRegion || off < a.dataStart+HeaderSize || off >= a.size || off&7 != 0 || (off-HeaderSize)/RegionSize != idx
				var h *blockHeader
				if !invalid {
					h = (*blockHeader)(a.ptr(off - HeaderSize))
					if atomic.LoadUint64(&h.Size)&blockFreeFlag == 0 {
						invalid = true
					}
				}
				if invalid {
					if prev == nil {
						atomic.StoreUint64(&r.freeHeads[class], 0)
					} else {
						prev.NextFree = 0
					}
					break
				}
				prev = h
				off = h.NextFree
			}
		}
	}
}

// Close requires all callers, including payload readers, to be finished. It
// refunds idle reservations so orderly file reopening does not strand claims.
// It is idempotent and safe for concurrent calls.
func (a *Arena) Close() error {
	a.reserveMu.Lock()
	defer a.reserveMu.Unlock()
	if !a.closed.CompareAndSwap(false, true) {
		return nil
	}
	base := unsafe.Pointer(a.basePtr.Load())
	if base == nil {
		return nil
	}
	a.drainIdleTLABsLocked()
	for i := range a.tlabs {
		if a.tlabs[i].inUse.Load() {
			a.closed.Store(false)
			return errors.New("arena: Close with an active allocator")
		}
	}
	for idx := a.dataStart / RegionSize; idx < a.meta.nextRegion; idx++ {
		if a.regions[idx].flags&regionPurging != 0 || !a.regionLocks[idx].mu.TryLock() {
			a.closed.Store(false)
			return errors.New("arena: Close with an active operation")
		}
		a.regionLocks[idx].mu.Unlock()
	}
	mapped := unsafe.Slice((*byte)(base), int(a.size))
	var syncErr error
	if a.fd != -1 {
		syncErr = unix.Msync(mapped, unix.MS_SYNC)
		if syncErr == nil {
			atomic.StoreUint64(&a.meta.dirtyFlag, 0)
			page := min(a.pageSize, a.size)
			syncErr = unix.Msync(mapped[:page], unix.MS_SYNC)
		}
	}
	a.basePtr.Store(nil)
	err := unix.Munmap(mapped)
	if err != nil {
		a.basePtr.Store((*byte)(base))
		a.closed.Store(false)
		return err
	}
	if a.fd != -1 {
		_ = unix.Flock(a.fd, unix.LOCK_UN)
		_ = unix.Close(a.fd)
		a.fd = -1
	}
	a.meta, a.regions, a.freeMasks = nil, nil, nil
	return syncErr
}

// BasePtr returns the base address of the live mapping, or nil after Close.
func (a *Arena) BasePtr() unsafe.Pointer { return unsafe.Pointer(a.basePtr.Load()) }
func (a *Arena) ptr(offset uint64) unsafe.Pointer {
	return unsafe.Add(unsafe.Pointer(a.basePtr.Load()), uintptr(offset))
}

func (a *Arena) isValidPayloadOffset(base unsafe.Pointer, offset uint64) bool {
	return base != nil && offset >= a.dataStart+HeaderSize && offset < a.size && offset&7 == 0
}

func (a *Arena) payloadRegionIdx(offset uint64) uint64 {
	if !a.isValidPayloadOffset(a.BasePtr(), offset) {
		panic("arena: invalid payload offset")
	}
	return (offset - HeaderSize) / RegionSize
}

// GetPtr resolves an owned offset without bounds or provenance checks.
// Returns nil for offset == 0 or after Close.
// CheckedPtr validates mapping bounds; PayloadCapacity also validates its header.
func (a *Arena) GetPtr(offset uint64) unsafe.Pointer {
	if offset == 0 {
		return nil
	}
	base := unsafe.Pointer(a.basePtr.Load())
	if base == nil {
		return nil
	}
	return unsafe.Add(base, uintptr(offset))
}

// CheckedPtr resolves offset after verifying it lies within the live mapping,
// returning nil for offset == 0 and panicking if out of bounds or closed.
func (a *Arena) CheckedPtr(offset uint64) unsafe.Pointer {
	if offset == 0 {
		return nil
	}
	base := unsafe.Pointer(a.basePtr.Load())
	if base == nil || offset >= a.size {
		panic("arena: offset outside live mapping")
	}
	return unsafe.Add(base, uintptr(offset))
}

// GetOffset converts a pointer inside the live mapping back to its byte offset,
// returning 0 for nil and panicking if ptr lies outside the live mapping.
func (a *Arena) GetOffset(ptr unsafe.Pointer) uint64 {
	if ptr == nil {
		return 0
	}
	base := unsafe.Pointer(a.basePtr.Load())
	diff := uintptr(ptr) - uintptr(base)
	if base == nil || uint64(diff) >= a.size {
		panic("arena: pointer outside live mapping")
	}
	return uint64(diff)
}
