//go:build unix

package arena_test

import (
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/banditmoscow1337/arena"
)

func ExampleNew() {
	a, err := arena.New(4 * arena.RegionSize)
	if err != nil {
		panic(err)
	}
	defer a.Close()

	off, err := a.Alloc(64)
	if err != nil {
		panic(err)
	}
	defer a.Free(off)

	buf := unsafe.Slice((*byte)(a.GetPtr(off)), 11)
	copy(buf, "hello arena")
	fmt.Println(string(buf))
	// Output: hello arena
}

func ExampleOpenFile() {
	dir, err := os.MkdirTemp("", "arena-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	path := filepath.Join(dir, "store.arena")
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		panic(err)
	}
	const size = 4 * arena.RegionSize
	if err := f.Truncate(size); err != nil {
		_ = f.Close()
		panic(err)
	}

	a, err := arena.OpenFile(f, size, arena.WithNonMoving())
	_ = f.Close() // Arena duplicates and locks the descriptor.
	if err != nil {
		panic(err)
	}

	off, err := a.Alloc(32)
	if err != nil {
		_ = a.Close()
		panic(err)
	}
	copy(unsafe.Slice((*byte)(a.GetPtr(off)), 9), "persisted")
	if err := a.Close(); err != nil {
		panic(err)
	}

	f2, err := os.OpenFile(path, os.O_RDWR, 0o600)
	if err != nil {
		panic(err)
	}
	a2, err := arena.OpenFile(f2, size, arena.WithNonMoving())
	_ = f2.Close()
	if err != nil {
		panic(err)
	}
	defer a2.Close()

	fmt.Println(string(unsafe.Slice((*byte)(a2.GetPtr(off)), 9)))
	a2.Free(off)
	// Output: persisted
}

func ExampleArena_AllocChunk() {
	a, err := arena.New(4 * arena.RegionSize)
	if err != nil {
		panic(err)
	}
	defer a.Close()

	const blockTotal = 64
	const count = 4
	chunk, err := a.AllocChunk(blockTotal*count, count)
	if err != nil {
		panic(err)
	}

	var offs [count]uint64
	for i := uint64(0); i < count; i++ {
		offs[i] = a.InitChunkBlock(chunk+i*blockTotal, blockTotal)
	}
	fmt.Println(a.PayloadCapacity(offs[0]))
	for _, off := range offs {
		a.Free(off)
	}
	// Output: 48
}
