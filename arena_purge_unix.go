//go:build unix && !linux && !darwin

package arena

import (
	"unsafe"

	"golang.org/x/sys/unix"
)

func (a *Arena) purgeRange(start, end uint64) error {
	return unix.Madvise(unsafe.Slice((*byte)(a.ptr(start)), int(end-start)), unix.MADV_DONTNEED)
}
