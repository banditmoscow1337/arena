//go:build linux

package arena

import (
	"errors"
	"unsafe"

	"golang.org/x/sys/unix"
)

func (a *Arena) purgeRange(start, end uint64) error {
	if a.fd != -1 {
		err := unix.Fallocate(a.fd, unix.FALLOC_FL_PUNCH_HOLE|unix.FALLOC_FL_KEEP_SIZE, int64(start), int64(end-start))
		if err == nil {
			return nil
		}
		if !errors.Is(err, unix.EOPNOTSUPP) && !errors.Is(err, unix.ENOSYS) {
			return err
		}
	}
	return unix.Madvise(unsafe.Slice((*byte)(a.ptr(start)), int(end-start)), unix.MADV_DONTNEED)
}
