//go:build unix

package arena

// Sizes include the 16-byte block header. The 8256 and 16448 classes hold
// an 8 KiB bitmap (including small container metadata) and a 16 KiB union buffer.
var sizeClasses = [SizeClassCount]uint64{
	64, 128, 272, 512, 1088, 1600, 2176, 4224, 8192,
	8256, 16448, 32832, 65600, 131136, 262208, 524352, 1048640, RegionSize,
}

var smallClassLUT [513]uint8

func init() {
	for i := range smallClassLUT {
		sz := uint64(i) << 4
		for c := 0; c < smallClassCount; c++ {
			if sz <= sizeClasses[c] {
				smallClassLUT[i] = uint8(c)
				break
			}
		}
	}
}

func tlabCacheLimits(class int) (int, uint16) {
	if class < smallClassCount {
		return tlabMagBatch, tlabMagMax
	}
	return tlabMagBatchLarge, tlabMagMaxLarge
}

func getSizeClass(size uint64) (int, uint64) {
	if size <= 8192 {
		c := int(smallClassLUT[(size+15)>>4])
		return c, sizeClasses[c]
	}
	return -1, size
}

func largeSizeClass(size uint64) (int, uint64) {
	for i := smallClassCount; i < SizeClassCount; i++ {
		if size <= sizeClasses[i] {
			return i, sizeClasses[i]
		}
	}
	return -1, size
}

// getExtendedSizeClass resolves both small and large size classes.
// Kept for test coverage of the full size-class table.
func getExtendedSizeClass(size uint64) (int, uint64) {
	class, total := getSizeClass(size)
	if class < 0 {
		return largeSizeClass(total)
	}
	return class, total
}

func (a *Arena) sizeClassFor(size uint64) (int, uint64) {
	if size <= 8192 {
		c := int(smallClassLUT[(size+15)>>4])
		return c, sizeClasses[c]
	}
	if a.mode.Load()&modeNonMoving != 0 {
		return largeSizeClass(size)
	}
	return -1, size
}

func blockSize(size uint64) (uint64, error) {
	if size > RegionSize-HeaderSize {
		return 0, ErrInvalidSize
	}
	return ((size + 7) &^ uint64(7)) + HeaderSize, nil
}
