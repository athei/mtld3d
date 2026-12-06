//! Exports whose first bytes are a fixed prologue that inline-hook engines can relocate.
//!
//! Overlays and capture tools hook `d3d9.dll` and `d3d8.dll` by their
//! exports: they decode the first instructions of the export with their own
//! length decoder, copy at least five bytes of whole instructions into a
//! trampoline, and write a `jmp rel32` over them. A decoder that does not
//! know one of those instructions skips the hook, and some decoders only know
//! the instruction forms MSVC emits at a function entry. What the compiler
//! emits for a short Rust function is neither fixed nor chosen with that in
//! mind, so every export the d3d9 and d3d8 APIs define on i386 is a naked
//! entry that starts with a prologue of its own and jumps to the Rust
//! function that does the work: `8B FF 55 8B EC 5D` (`mov edi, edi; push
//! ebp; mov ebp, esp; pop ebp`), whose first five bytes are the Windows
//! hot-patch prologue. A hook engine copies the first three instructions,
//! exactly five bytes.
//!
//! The `jmp` to the body follows the prologue, so no relative branch sits in
//! the bytes a hook engine displaces. The entry does not touch the arguments
//! or the stack the body sees, so the body runs with the caller's frame as if
//! it had been called directly.
//!
//! The five bytes before an entry are not guaranteed to be padding: the
//! linker places the entries, and one can start its section. A hook engine
//! that writes the hot-patch long jump in front of the entry has to check
//! those bytes itself; a plain detour never touches them.
//!
//! The ARM64X build exports the body through a plain wrapper: its code is
//! ARM64EC or ARM64, which no x86 hook engine decodes either way.
//!
//! A crate of its own, holding the macro alone, because both DLL crates
//! declare their exports with it: the export prologue is DLL wiring, which
//! `mtld3d-core` (pure logic) and `mtld3d-shared` (transport definitions and
//! cross-runtime helpers) do not carry.

#![no_std]

/// Export `$body` under the name `$export` behind the fixed hook prologue.
///
/// The entry repeats the body's signature, so on i386 the symbol carries the
/// same stdcall decoration (`_Name@N`) the body would. `const fn` marks a body
/// that is a `const fn`: the ARM64X wrapper is then one too, while a naked
/// entry has no `const` form and ignores it.
#[macro_export]
macro_rules! hookable_export {
    ($(#[$attr:meta])* $export:literal => const fn $($rest:tt)*) => {
        $crate::hookable_export!(@entry [const] $(#[$attr])* $export => fn $($rest)*);
    };
    ($(#[$attr:meta])* $export:literal => fn $($rest:tt)*) => {
        $crate::hookable_export!(@entry [] $(#[$attr])* $export => fn $($rest)*);
    };
    (
        @entry [$($qualifier:tt)*]
        $(#[$attr:meta])*
        $export:literal => fn $entry:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:path;
    ) => {
        // The `sym` operands below accept any function, so this makes a body
        // whose signature or calling convention differs from the entry's a
        // compile error on every arch.
        const _: extern "system" fn($($ty),*) $(-> $ret)? = $body;

        $(#[$attr])*
        #[cfg(target_arch = "x86")]
        #[unsafe(export_name = $export)]
        // SAFETY: the entry runs the hot-patch prologue, which leaves every
        // register and the stack as it found them (`ebp` is pushed and popped
        // again, `mov` of a register onto itself changes nothing), then jumps
        // to a body with the same signature and calling convention, so the
        // body sees the caller's arguments and returns to the caller.
        #[unsafe(naked)]
        pub extern "system" fn $entry($($arg: $ty),*) $(-> $ret)? {
            ::core::arch::naked_asm!(
                ".byte 0x8b, 0xff",
                ".byte 0x55",
                ".byte 0x8b, 0xec",
                ".byte 0x5d",
                "jmp {body}",
                body = sym $body,
            )
        }

        $(#[$attr])*
        #[cfg(not(target_arch = "x86"))]
        #[unsafe(export_name = $export)]
        pub $($qualifier)* extern "system" fn $entry($($arg: $ty),*) $(-> $ret)? {
            $body($($arg),*)
        }
    };
}
