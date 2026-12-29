//! The tests that need Win32, Wine or the PE build, in the files their portable siblings have.
//!
//! A test lives here when it cannot compile or cannot hold without Win32: it
//! drives user32 windows and messages, GDI through `GetDC`, a fullscreen
//! display mode, Direct3D 11, the PE exports and loader, the panic hook only
//! the PE build installs, or a behaviour of Wine's Mac driver. Each file is
//! named after the portable file whose subject it shares and imports that
//! file's helpers through `crate::<file>::`; a file with no portable sibling
//! covers a subject only Win32 has. The tree is declared once, in `main.rs`,
//! so no file in it carries a platform `cfg` of its own; `d3d8` is declared
//! for i686 alone, the one arch `d3d8.dll` is built for.

mod additional_swap_chain;
mod back_buffer_chain;
mod capture_chord;
mod client_surface;
mod cursor_placement;
mod cursor_resize;
// `d3d8.dll` is built for i686 alone.
#[cfg(target_arch = "x86")]
mod d3d8;
mod d3d9ex;
mod d3d9ex_reset;
mod d3d9ex_shared_texture;
mod d3dperf;
mod device;
mod exception_handler;
mod export_prologues;
mod fault_report;
mod file_version;
mod forwarded_exports;
mod fullscreen_display;
mod implicit_surface;
mod kept_view_display;
mod lock_lifetime;
mod mrt;
mod multi_device;
mod packed_buffers;
mod panic_report;
mod present_clock;
mod present_messages;
mod render_scale;
mod render_target;
mod render_target_staging;
mod reparent_display;
mod reset_messages;
mod same_size_reset;
mod shared_index_pages;
mod startup_log;
mod textures;
mod unwritten_levels;
// The sequence is i386 code, which only the 32-bit `d3d9.dll` carries.
#[cfg(target_arch = "x86")]
mod vtable_marker;
mod window_lifecycle;
mod window_procedure;
