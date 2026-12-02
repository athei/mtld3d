/*
 * Included ahead of every C++ source snmalloc-sys compiles for the ARM64EC
 * half of the ARM64X build (`-include`, from the Makefile's PE_CC block).
 *
 * clang compiles that half for llvm-mingw's `arm64ec-w64-mingw32`, which
 * defines the x64 macros (`__x86_64__`, and `_M_X64` through `_mingw_mac.h`)
 * because ARM64EC code is written against the x64 headers. snmalloc takes
 * those macros for an x64 target and picks its x86 code, inline x86 assembly
 * among it, which ARM64EC code cannot contain; it recognises ARM64EC by
 * `_M_ARM64EC` only, which an MSVC target defines and llvm-mingw's does not.
 *
 * So the C headers snmalloc reads, whose x64 declarations ARM64EC code needs,
 * are read here first, under the x64 macros, and the macros are then taken
 * away and `_M_ARM64EC` given, which leaves snmalloc its ARM layer
 * (`aal_arm.h`) and its generic copy routine. The headers are read once, so
 * what snmalloc includes later is already there. `stdlib.h` is also what
 * snmalloc's Windows layer calls `abort` from without including it.
 *
 * cc-rs rebuilds snmalloc-sys when the flag that names this file changes, not
 * when the file does: after an edit here, `cargo clean -p snmalloc-sys
 * --target arm64ec-pc-windows-msvc` in `windows/` makes the next build read it.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <bcrypt.h>

#undef __x86_64__
#undef __amd64__
#undef _M_X64
#undef _M_AMD64
#define _M_ARM64EC 1
