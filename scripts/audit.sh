#!/bin/sh
#
# Mechanical gate for the rules in docs/CONVENTIONS.md that a linter cannot
# express. clippy covers lint-shaped rules; these are the grep-shaped ones,
# and without a gate they drift. Run by `make audit`, which `make check` calls
# before every commit.
#
#   scripts/audit.sh                  audit the whole tree
#   scripts/audit.sh --file <path>    the per-file subset, for an editor hook
#   scripts/audit.sh --update-derives regenerate scripts/derive_inventory.txt
#
# POSIX sh + awk only: no bashisms, and no GNU awk extensions (`\s`, `\b`),
# since the stock macOS awk has neither.

set -eu

cd "$(git rev-parse --show-toplevel)"

INVENTORY=scripts/derive_inventory.txt
COVERAGE=windows/tests/COVERAGE.md
COVERAGE_TESTS=windows/tests/tests

# Files permitted to hold each narrowly-scoped exception. These are sets, not
# counts: a new site fails even if an old one was deleted in the same change.
ALLOW_SITES='unix/unix/src/metal.rs
unix/unix/src/metal/command.rs
windows/core/src/config.rs'

ONCELOCK_SITES='unix/shared/src/crumb.rs
unix/unix/src/metal/blit.rs
unix/unix/src/metal/clear_quad.rs
unix/unix/src/metal/null_texture.rs
unix/unix/src/metal/present.rs
unix/unix/src/metal/upload_quad.rs
unix/unix/src/metal/upscale.rs'

INLINE_ALWAYS_SITES='unix/shared/src/crumb.rs'

USED_SITES='windows/d3d9/src/platform/win32/thread_exit.rs'
USED_MESSAGE='#[used] outside USED_SITES in scripts/audit.sh: a new site must be in the Win32 arm (windows/d3d9/src/platform/win32/) and is added to USED_SITES with its reason in that section'

# The end-to-end tests that share one process. A thread one of them spawns
# goes through the harness's `in_flight::spawn_scoped`, which names it after
# the test, so a panic on it and the device it creates attribute to the test
# rather than to `<unnamed>`; the raw spawn calls are banned here.
E2E_TESTS_DIR=windows/tests/tests/e2e
E2E_SPAWN='\.spawn(_scoped)?\(|thread::spawn\(|thread::Builder'
E2E_SPAWN_MESSAGE='raw thread spawn in an end-to-end test: use mtld3d_tests::spawn_scoped, which names the worker after its test'

# A thread the unix crate spawns itself starts through `scheduling::spawn`,
# which states its scheduling class where it is created. The other sites
# start threads off a frame's path at the default class: the threads of
# `d3d9` (Win32 threads under Wine, and the perf-tracking calibration worker
# in a native build too), the prewarm and startup workers of `mtld3d-core`,
# and in its `air_parity` example, which is no part of the renderer, a thread
# that waits for the end of the process that started this one. Unit tests and
# the test crates (`windows/tests`, `unix/e2e`, `unix/conformance`) start
# threads of their own and are left out. The patterns: a `thread::` path to
# `Builder`, `spawn` or `scope`, those names in a one-line `thread::{...}`
# import, a bare `Builder::new`, and `spawn_scoped`.
THREAD_SPAWN='thread::Builder|thread::(spawn|scope)([^A-Za-z0-9_]|$)|thread::\{[^}]*(Builder|spawn|scope)|(^|[^A-Za-z0-9_:])Builder::new([^A-Za-z0-9_]|$)|spawn_scoped'
THREAD_SPAWN_SITES='unix/unix/src/scheduling.rs
windows/core/examples/air_parity/own_caches.rs
windows/core/src/shader_prewarm.rs
windows/core/src/startup_work.rs
windows/d3d9/src/encoder/calibration.rs
windows/d3d9/src/platform/win32/log_sink.rs
windows/d3d9/src/device/mem_watch.rs'
THREAD_SPAWN_EXEMPT='^(windows/tests|unix/e2e|unix/conformance)/|/tests(\.rs$|/)'
THREAD_SPAWN_MESSAGE='thread started outside unix/unix/src/scheduling.rs: start it through scheduling::spawn with its ThreadClass'

# A thread the PE side starts is waited for through `JoinHandle::is_finished`,
# never `JoinHandle::join`: Wine can invalidate a thread handle held for a long
# session, and `join` panics on the failed wait, which aborts the process. The
# empty-argument `.join()` is the thread join (a slice or path join takes an
# argument). Unit tests run natively on the host, and the end-to-end crate
# joins the scoped workers it spawned moments before, so both are left out.
PE_JOIN='\.join\(\)|JoinHandle::join'
PE_JOIN_MESSAGE='thread join on the PE side: poll JoinHandle::is_finished, then drop the handle'
PE_JOIN_EXEMPT='^windows/tests/|/tests(\.rs$|/)'

# The COM entry points that hold the device's API lock: every
# `extern "system" fn` defined in these files opens with `let _api =`. The
# cursor window procedure is the one exception, by the names of its Unicode and
# ANSI entries: it runs on the window thread, which a thunk holding the lock
# sends synchronous messages to.
API_LOCK_FILES='windows/d3d9/src/device.rs
windows/d3d9/src/device/extended.rs
windows/d3d9/src/device/cursor.rs
windows/d3d9/src/platform/win32/cursor.rs
windows/d3d9/src/texture.rs
windows/d3d9/src/surface.rs
windows/d3d9/src/vertex_buffer.rs
windows/d3d9/src/index_buffer.rs
windows/d3d9/src/swapchain.rs
windows/d3d9/src/query.rs
windows/d3d9/src/state_block.rs
windows/d3d9/src/vertex_decl.rs
windows/d3d9/src/vertex_shader.rs
windows/d3d9/src/pixel_shader.rs
windows/d3d8/src/device.rs
windows/d3d8/src/device/copy.rs
windows/d3d8/src/device/shaders.rs
windows/d3d8/src/device/state.rs
windows/d3d8/src/resource.rs
windows/d3d8/src/swapchain.rs'
API_LOCK_EXEMPT='cursor_wnd_proc cursor_wnd_proc_a'

# A pointer the application hands a PE entry point promises no alignment, so
# the entry point reaches it only through the alignment-free helpers of
# `mtld3d_shared::ffi_boundary`. The vectored exception handler is the one
# `extern "system" fn` whose pointers come from the system instead. Both DLL
# crates' sources are checked.
APP_POINTER_FILES='^windows/(d3d9|d3d8)/src/.*\.rs$'
APP_POINTER_EXEMPT='windows/d3d9/src/platform/win32/crash.rs'
APP_POINTER_INPTR="InPtr(Mut)?(::)?<('[a-z_]+, *)?(mtld3d_types::)?(D3D|Guid|LUID)"
APP_POINTER_INPTR_MESSAGE='InPtr/InPtrMut over an application struct: read it with ValueIn, write it with OutPtr'

# The system `d3d9` and `d3d8` run on is reached through each crate's
# `platform.rs`, and the Win32 implementation lives there or under
# `platform/`. Everywhere else in either crate is free of it, so it declares
# no foreign function and no cfg that tells builds apart.
PLATFORM_FILES='^windows/(d3d9|d3d8)/src/.*\.rs$'
PLATFORM_HOME='^windows/(d3d9|d3d8)/src/platform(\.rs$|/)'

# The unix crate picks its host once, in `metal/macdrv.rs`, and `lib.rs` names
# the Wine exports a native build leaves out. No other file of the crate tells
# the two builds apart.
HOST_DIR=unix/unix/src
HOST_HOME='^unix/unix/src/(lib\.rs|metal/macdrv\.rs)$'

# The end-to-end test crate runs on Win32 under Wine and natively on macOS.
# Its harness reaches the system through `src/platform.rs`, and the tests that
# need Win32 sit in the `tests/e2e/win32/` tree that `tests/e2e/main.rs`
# declares once. So an OS cfg lives only in those two declaring files and in
# the platform implementations; a foreign function is declared only by a
# platform implementation, a Win32-only test, a binary of its own or a probe;
# and a portable test file uses nothing of `mtld3d_tests::os`.
TESTS_DIR=windows/tests
TESTS_OS_CFG='(windows|unix|target_os|target_family|target_vendor|target_env)'
TESTS_CFG_HOME='^windows/tests/(src/platform(\.rs$|/)|tests/e2e/main\.rs$)'
TESTS_IMPORT_HOME='^windows/tests/(src/platform/|tests/e2e/win32/|tests/[^/]*\.rs$|examples/|build\.rs$)'
TESTS_PORTABLE='^windows/tests/tests/e2e/'
TESTS_PLATFORM_TREES='^windows/tests/tests/e2e/(win32|native)/'
TESTS_OS_USE_MESSAGE='mtld3d_tests::os or the win32 tree reached from a portable end-to-end test: a test that needs it belongs in tests/e2e/win32/ or tests/e2e/native/'

status=0

# Report a finding and name the section of docs/CONVENTIONS.md it comes from,
# so the fix is one lookup away rather than a guess.
report() {
    section=$1
    shift
    printf '\n== %s\n   docs/CONVENTIONS.md § %s\n' "$1" "$section" >&2
    shift
    printf '%s\n' "$@" | sed 's/^/   /' >&2
    status=1
}

# --- individual checks -------------------------------------------------------

# Every doc block of >= 2 lines is: title / empty doc line / body. Also caps
# every doc line at the 100 columns rustfmt gives code.
doc_shape() {
    awk '
        function text(l,   t) {
            t = l
            sub(/^[ \t]*/, "", t)
            sub(/^\/\/[\/!]/, "", t)
            return t
        }
        function is_doc(l,   t) {
            t = l
            sub(/^[ \t]*/, "", t)
            if (t ~ /^\/\/\/\//) return 0      # //// is a divider, not a doc
            if (t ~ /^\/\/\//)   return 1
            if (t ~ /^\/\/!/)    return 1
            return 0
        }
        function blank(l,   t) {
            t = text(l)
            gsub(/[ \t\r]/, "", t)
            return t == ""
        }
        FNR == 1 { run = 0 }
        {
            if (!is_doc($0)) { run = 0; next }
            run++
            if (length($0) > 100)
                printf "%s:%d: doc line is %d columns (max 100)\n", FILENAME, FNR, length($0)
            if (run == 1) {
                title_line = FNR
                title_blank = blank($0)
            }
            if (run == 2) {
                if (title_blank)
                    printf "%s:%d: doc block opens with an empty line; line 1 must be the title\n", \
                        FILENAME, title_line
                else if (!blank($0))
                    printf "%s:%d: line 2 of a doc block must be an empty doc line (title / blank / body)\n", \
                        FILENAME, FNR
            }
        }
    ' "$@"
}

# A `#[cfg(...test...)]` attribute directly above a braced `mod ... {` is an
# inline test module. Tests belong in `<stem>/tests.rs` so that editing one
# stops producing a diff against the production file it tests.
inline_tests() {
    awk '
        FNR == 1 { attr = -1 }
        /^#\[cfg\(.*test.*\)\]/ { attr = FNR; next }
        attr == FNR - 1 && /^mod [A-Za-z_][A-Za-z0-9_]* \{/ {
            printf "%s:%d: %s\n", FILENAME, FNR, $0
        }
    ' "$@"
}

# The end-to-end suite's index, matched in both directions. Every test file has
# a row in COVERAGE.md saying what it pins, and every row names a file that
# exists: a file with no row is coverage nobody can find from the index, and a
# row with no file claims coverage that no longer runs.
#
# The files are the modules of the one-process suite under `tests/e2e/`, its
# `win32/` and `native/` trees included, and the binaries beside it. A row
# names its file by the path under `tests/e2e/` (`win32/device.rs`), or under
# `tests/` for a binary of its own, so two files of one name in two trees each
# need their own row. `tests/e2e/main.rs`, `tests/e2e/win32.rs` and
# `tests/e2e/native.rs` declare modules (the last also the helpers its tree
# shares) and pin nothing, so they have no row. The first cell of a table row is the
# file the row documents, so the row set is the backticked `*.rs` path that
# opens a `|`-delimited line, and it must equal the set of file keys, each
# key named by exactly one row.
coverage_keys() {
    git ls-files "$COVERAGE_TESTS" | while IFS= read -r file; do
        case $file in
        "$COVERAGE_TESTS"/e2e/main.rs | "$COVERAGE_TESTS"/e2e/win32.rs | "$COVERAGE_TESTS"/e2e/native.rs) ;;
        "$COVERAGE_TESTS"/e2e/*.rs) printf '%s\n' "${file#"$COVERAGE_TESTS"/e2e/}" ;;
        "$COVERAGE_TESTS"/*/*) ;;
        "$COVERAGE_TESTS"/*.rs) printf '%s\n' "${file#"$COVERAGE_TESTS"/}" ;;
        esac
    done
}

coverage_matrix() {
    rows=$(sed -n 's/^| *`\([^`]*\.rs\)` *|.*/\1/p' "$COVERAGE")
    keys=$(coverage_keys)
    for key in $keys; do
        printf '%s\n' "$rows" | grep -qxF "$key" ||
            printf '%s: no row in %s for `%s`\n' "$COVERAGE_TESTS" "$COVERAGE" "$key"
    done
    printf '%s\n' "$rows" | LC_ALL=C sort | uniq -d | while IFS= read -r row; do
        printf '%s: more than one row names `%s`\n' "$COVERAGE" "$row"
    done
    for row in $rows; do
        printf '%s\n' "$keys" | grep -qxF "$row" ||
            printf '%s: row names `%s`, which is no test file under %s/ or %s/e2e/\n' \
                "$COVERAGE" "$row" "$COVERAGE_TESTS" "$COVERAGE_TESTS"
    done
}

# The first statement of every `extern "system" fn` in the device and child
# files is `let _api = ...;`, the guard on the device's API lock. Items (`use`,
# `const`) and comments may come first, a statement may not, so a thunk added
# later cannot run outside the lock without failing here. `pub` and `const`
# headers count; a header may span several lines and ends at its `{`.
api_lock_first() {
    awk -v exempt="$API_LOCK_EXEMPT" '
        FNR == 1 { state = 0 }
        state == 0 && /^(pub )?(const )?extern "system" fn / {
            name = $0
            sub(/^.*extern "system" fn /, "", name)
            sub(/\(.*/, "", name)
            hdr = FNR
            state = index(" " exempt " ", " " name " ") ? 0 : 1
        }
        state == 1 {
            if ($0 ~ /\{[ \t]*$/) state = 2
            next
        }
        state == 2 {
            if ($0 ~ /^[ \t]*$/ || $0 ~ /^[ \t]*\/\// || $0 ~ /^[ \t]*(use|const) /) next
            if ($0 !~ /^    let _api = /)
                printf "%s:%d: %s does not open with `let _api = ...;`\n", FILENAME, hdr, name
            state = 0
        }
    ' "$@"
}

# A pointer parameter of an `extern "system" fn` turned into a reference (`&*p`,
# `p.as_ref()`, `p.as_mut()`), read or written through `*p`, `p.read()` or
# `p.write()`, or made a typed slice,
# in that function's body. A byte view (`p.cast::<u8>()`) and a cast to one of
# the layer's own COM wrappers (`Direct3D...`) are exempt: bytes have no
# alignment, and a wrapper is an object the layer made.
app_pointer_derefs() {
    awk '
        function flag(line, name,    w) {
            if (line ~ ("[^A-Za-z0-9_]" name "\\.cast::<(u8|Direct3D[A-Za-z0-9]*)>")) return 0
            w = "(^|[^A-Za-z0-9_])"
            if (line ~ ("&(mut )?\\*" name "([^A-Za-z0-9_]|$)")) return 1
            if (line ~ (w "\\*" name "[ \t]*(=[^=]|\\.cast|\\.add|\\)|;|})")) return 1
            if (line ~ (w name "\\.(cast[^.]*\\.)?(read|write|as_ref|as_mut)\\(")) return 1
            if (line ~ ("from_raw_parts(_mut)?\\([ \t]*" name "([^A-Za-z0-9_]|$)")) return 1
            if (line ~ ("ptr::(read|write)\\([ \t]*" name "[.,)]")) return 1
            if (line ~ ("copy(_nonoverlapping)?\\(.*[^A-Za-z0-9_.]" name "[,)]")) return 1
            return 0
        }
        FNR == 1 { state = 0 }
        state == 0 && /extern "system" fn / { sig = ""; state = 1; hdr = FNR }
        state == 1 {
            sig = sig " " $0
            if ($0 ~ /\{[ \t]*$/) {
                n = 0
                s = sig
                sub(/^[^(]*\(/, "", s)
                while (match(s, /[a-z_][a-z_0-9]*: \*(mut|const) /)) {
                    p = substr(s, RSTART, RLENGTH)
                    sub(/:.*/, "", p)
                    if (p != "this" && p !~ /^_/) names[++n] = p
                    s = substr(s, RSTART + RLENGTH)
                }
                state = (n > 0) ? 2 : 0
            }
            next
        }
        state == 2 {
            if ($0 ~ /^}/) { state = 0; next }
            if ($0 ~ /^[ \t]*\/\//) next
            for (i = 1; i <= n; i++)
                if (flag($0, names[i])) {
                    printf "%s:%d: `%s` in %s\n", FILENAME, FNR, names[i], $0
                    break
                }
        }
    ' "$@"
}

# A Win32 import or a platform cfg outside `platform.rs` and `platform/`: an
# `unsafe extern` block, a `#[link(`, `os::windows`, or a `cfg`, `cfg!` or
# `cfg_attr` that names `windows`, `unix` or a `target_*` key.
platform_split() {
    cfg_split '(windows|unix|target_[a-z0-9_]+)' 'platform cfg' 1 "$@"
}

# A `cfg`, `cfg!` or `cfg_attr` naming `native_d3d` outside `metal/macdrv.rs` and `lib.rs`.
host_split() {
    cfg_split 'native_d3d' 'native_d3d cfg' 0 "$@"
}

# An OS cfg in the end-to-end test crate: `windows`, `unix` or a `target_os`,
# `target_family`, `target_vendor` or `target_env` key. `target_arch` and
# `target_pointer_width` name a CPU, not a platform, and stay legal.
tests_os_cfg() {
    cfg_split "$TESTS_OS_CFG" 'OS cfg' 0 "$@"
}

# A foreign import: a `#[link` attribute, or an `extern` block (`extern "ABI" {`,
# `unsafe` or not), which declares functions another image defines. An
# `extern "system" fn` type or definition is no import. Each line has its
# string literals emptied and is cut at its first `//` first.
tests_imports() {
    awk '
        /^[ \t]*\/\// { next }
        {
            code = $0
            gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            sub(/\/\/.*/, "", code)
            if (code ~ /#\[link/ || code ~ /(^|[^A-Za-z0-9_])extern[ \t]+("[^"]*"[ \t]*)?\{/)
                printf "%s:%d: foreign import in %s\n", FILENAME, FNR, $0
        }
    ' "$@"
}

# What a portable end-to-end test may not reach: `mtld3d_tests::os` in any
# form (`::os::`, `os as x`, `os` in a `use mtld3d_tests::{...}` group), an
# `os` module under any other name the crate was renamed to (`t::os::` or
# `use t::os as p` after `use mtld3d_tests as t`), a bare `os::` path an import brought in, the two
# extension traits and the Win32-only window style, and the `win32` tree
# (`crate::win32`, `super::win32`, `win32` in a `use crate::{...}` or
# `use super::{...}` group). `std::os` and `core::os` are other modules and
# pass. Each line has its string literals and its one-line `/* */` comments
# emptied and is cut at its first `//` first; a `use` group is followed
# across lines to its `;`. A block comment spanning lines is read as code.
tests_os_use() {
    awk '
        function word(name) {
            return "(^|[^A-Za-z0-9_:])" name "([^A-Za-z0-9_]|$)"
        }
        function finding() {
            printf "%s:%d: %s\n", FILENAME, FNR, $0
        }
        # Whether `s` names a module `os` under a path other than `std` or
        # `core`: `t::os::x`, and `t::os` imported or renamed (`use t::os as p`).
        function renamed_os(s,   rest, name) {
            rest = s
            while (match(rest, /[A-Za-z_][A-Za-z0-9_]*::os([^A-Za-z0-9_]|$)/)) {
                name = substr(rest, RSTART, RLENGTH)
                sub(/::os.*$/, "", name)
                if (name != "std" && name != "core") return 1
                rest = substr(rest, RSTART + RLENGTH)
            }
            return 0
        }
        FNR == 1 { group = "" }
        /^[ \t]*\/\// { next }
        {
            code = $0
            gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            gsub(/\/\*([^*]|\*+[^*\/])*\*+\//, "", code)
            sub(/\/\/.*/, "", code)
            if (code ~ /(^|[^A-Za-z0-9_])use[ \t]+mtld3d_tests::\{/) group = "tests"
            else if (code ~ /(^|[^A-Za-z0-9_])use[ \t]+(crate|super)::\{/) group = "crate"
            hit = 0
            if (code ~ /mtld3d_tests::os([^A-Za-z0-9_]|$)/) hit = 1
            if (code ~ /(^|[^A-Za-z0-9_:])os::/) hit = 1
            if (renamed_os(code)) hit = 1
            if (code ~ /(^|[^A-Za-z0-9_])(HarnessWin32|SurfaceDcGdi|OsWindowStyle)([^A-Za-z0-9_]|$)/) hit = 1
            if (code ~ /(crate|super)::win32([^A-Za-z0-9_]|$)/) hit = 1
            if (group == "tests" && code ~ word("os")) hit = 1
            if (group == "crate" && code ~ word("win32")) hit = 1
            if (hit) finding()
            if (code ~ /;/) group = ""
        }
    ' "$@"
}

# Every `cfg`, `cfg!` or `cfg_attr` that names one of `$1`, reported as `$2`,
# and with `$3` set the Win32 imports too. A cfg is read up to its closing
# parenthesis, which may be lines later. One still open at the end of its
# file is a finding. Each line is cut at its first `//` first.
cfg_split() {
    names=$1 what=$2 imports=$3
    shift 3
    awk -v names="$names" -v what="$what" -v imports="$imports" '
        function depth(s,   t, o, c) {
            t = s; o = gsub(/\(/, "", t)
            t = s; c = gsub(/\)/, "", t)
            return o - c
        }
        # The cfg expression alone: `s` cut after the parenthesis that closes it.
        function closed(s,   i, c, d, seen) {
            d = 0; seen = 0
            for (i = 1; i <= length(s); i++) {
                c = substr(s, i, 1)
                if (c == "(") { d++; seen = 1 }
                else if (c == ")") { d--; if (seen && d == 0) return substr(s, 1, i) }
            }
            return s
        }
        function names_platform(s) {
            return closed(s) ~ ("(^|[^A-Za-z0-9_])" names "([^A-Za-z0-9_]|$)")
        }
        function finding(line, what) {
            printf "%s:%d: %s in %s\n", FILENAME, line, what, text
        }
        # Every cfg in `s`. One left open continues on the next lines.
        function scan(s) {
            while (match(s, /(^|[^A-Za-z0-9_])cfg(_attr)?!?[ \t]*\(/)) {
                cfg = substr(s, RSTART)
                start = FNR
                if (depth(closed(cfg)) != 0) { nest = 1; open_file = FILENAME; open_text = $0; return }
                if (names_platform(cfg)) finding(start, what)
                s = substr(cfg, length(closed(cfg)) + 1)
            }
        }
        # A cfg the scan never closed hides every line after it.
        function unclosed() {
            if (nest > 0) printf "%s:%d: cfg never closed in %s\n", open_file, start, open_text
            nest = 0
        }
        FNR == 1 { unclosed() }
        END { unclosed() }
        /^[ \t]*\/\// { next }
        { code = $0; gsub(/"([^"\\]|\\.)*"/, "\"\"", code); sub(/\/\/.*/, "", code) }
        nest > 0 {
            cfg = cfg " " code
            if (depth(closed(cfg)) == 0) {
                nest = 0
                if (names_platform(cfg)) finding(start, what)
                scan(substr(cfg, length(closed(cfg)) + 1))
            }
            next
        }
        {
            text = $0
            if (imports && code ~ /unsafe[ \t]+extern([ \t]+"[^"]*")?[ \t]*\{/) finding(FNR, "unsafe extern block")
            if (imports && code ~ /#\[link\(/) finding(FNR, "#[link(")
            if (imports && code ~ /os::windows/) finding(FNR, "os::windows")
            scan(code)
        }
    ' "$@"
}

# Every `used` attribute in any spelling: `#[used]`, `#[used(linker)]`,
# `#[used(compiler)]`, and `used` among the attributes of a `cfg_attr`. Each
# line has its string literals and its one-line `/* */` comments emptied and
# is cut at its first `//` first, as `tests_os_use` reads it, so a comment, a
# doc example or a string that mentions the attribute is no finding; a block
# comment spanning lines is read as code.
used_attrs() {
    awk '
        /^[ \t]*\/\// { next }
        {
            code = $0
            gsub(/"([^"\\]|\\.)*"/, "\"\"", code)
            gsub(/\/\*([^*]|\*+[^*\/])*\*+\//, "", code)
            sub(/\/\/.*/, "", code)
            if (code ~ /#[ \t]*\[[ \t]*used[ \t]*[](]/ ||
                (code ~ /cfg_attr[ \t]*\(/ && code ~ /[(,][ \t]*used[ \t]*[]),(]/))
                printf "%s:%d: %s\n", FILENAME, FNR, $0
        }
    ' "$@"
}

# The findings of `used_attrs` in a file outside USED_SITES.
used_strays() {
    used_attrs "$@" | while IFS= read -r line; do
        printf '%s\n' "$USED_SITES" | grep -qxF "${line%%:*}" || printf '%s\n' "$line"
    done
}

# Every thread spawn outside THREAD_SPAWN_SITES, as `file:line: text`. A line
# that is a comment is no finding.
thread_strays() {
    grep -HnE "$THREAD_SPAWN" "$@" | grep -vE '^[^:]+:[0-9]+:[ \t]*//' | while IFS= read -r line; do
        printf '%s\n' "$THREAD_SPAWN_SITES" | grep -qxF "${line%%:*}" || printf '%s\n' "$line"
    done
}

# Every type deriving Clone and/or Copy, as `path Type Derives`. The committed
# inventory is diffed against this, so a speculative derive cannot slip in
# unnoticed: adding one means consciously recording it.
derive_scan() {
    awk '
        /^[ \t]*#\[derive\(/ {
            if ($0 ~ /Clone/ || $0 ~ /Copy/) {
                pending = $0
                pfile = FILENAME
            }
            next
        }
        pending != "" {
            # Attributes and doc comments may sit between the derive and the item.
            if ($0 ~ /^[ \t]*#\[/ || $0 ~ /^[ \t]*\/\//) next
            if (match($0, /(struct|enum|union)[ \t]+[A-Za-z_][A-Za-z0-9_]*/)) {
                name = substr($0, RSTART, RLENGTH)
                sub(/^(struct|enum|union)[ \t]+/, "", name)
                list = pending
                sub(/^[ \t]*#\[derive\(/, "", list)
                sub(/\)\].*$/, "", list)
                gsub(/[ \t]/, "", list)
                printf "%s %s %s\n", pfile, name, list
            }
            pending = ""
        }
    ' "$@" | LC_ALL=C sort
}

# A pattern that must not appear at all, anywhere. Mentioning it in a comment is
# fine — the rules are discussed in the prose of the very files they govern.
banned() {
    pattern=$1
    section=$2
    message=$3
    shift 3
    # -H, not just -n: with a single file grep omits the filename, and the
    # comment filter below keys on the `file:line:` prefix.
    hits=$(grep -HnE "$pattern" "$@" | grep -vE '^[^:]+:[0-9]+:[ \t]*//' || true)
    if [ -n "$hits" ]; then
        report "$section" "$message" "$hits"
    fi
}

# A pattern that must not appear in a COMMENT. The inverse of `banned`: these are
# release-hygiene rules, and the only place they can be broken is the prose.
banned_in_comments() {
    pattern=$1
    section=$2
    message=$3
    shift 3
    hits=$(grep -HnE "^[ \t]*(//|///|//!|#).*($pattern)" "$@" || true)
    if [ -n "$hits" ]; then
        report "$section" "$message" "$hits"
    fi
}

# A pattern confined to a known set of files: flag any file outside the set.
confined() {
    pattern=$1
    section=$2
    message=$3
    permitted=$4
    shift 4
    hits=$(grep -lE "$pattern" "$@" || true)
    strays=''
    for hit in $hits; do
        if ! printf '%s\n' "$permitted" | grep -qxF "$hit"; then
            strays="$strays$hit
"
        fi
    done
    if [ -n "$strays" ]; then
        report "$section" "$message" "$(printf '%s' "$strays")"
    fi
}

# --- modes -------------------------------------------------------------------

case "${1:-}" in
--update-derives)
    derive_scan $(git ls-files '*.rs') >"$INVENTORY"
    printf 'wrote %s (%d types)\n' "$INVENTORY" "$(wc -l <"$INVENTORY")"
    exit 0
    ;;
--file)
    file=${2:?--file needs a path}
    # An editor hook's view: only the checks that a single file can answer.
    case $file in *.rs) ;; *) exit 0 ;; esac
    [ -f "$file" ] || exit 0

    findings=$(doc_shape "$file")
    [ -z "$findings" ] || report 'Doc comments' 'doc-comment shape' "$findings"

    findings=$(inline_tests "$file")
    [ -z "$findings" ] || report 'Unit tests live in <stem>/tests.rs' \
        "inline test module: declare it as 'mod tests;' and move the body to $(dirname "$file")/$(basename "$file" .rs)/tests.rs" \
        "$findings"

    if printf '%s\n' "$API_LOCK_FILES" | grep -qxF "$file"; then
        findings=$(api_lock_first "$file")
        [ -z "$findings" ] || report 'Every device entry point holds the API lock' \
            'entry point outside the device API lock' "$findings"
    fi

    banned 'pub\(crate\)' 'No pub(crate) — use module hierarchy' \
        'pub(crate) visibility' "$file"
    banned 'extern "stdcall"' 'extern "system" everywhere, not extern "stdcall"' \
        'extern "stdcall"' "$file"
    banned 'msg_send!|(^|[^_A-Za-z0-9])class!\(|sel!\(' 'No raw msg_send! — use typed objc2-* bindings' \
        'untyped Obj-C selector' "$file"
    banned 'MainThreadMarker::new_unchecked' 'AppKit work runs on the main thread' \
        'unchecked MainThreadMarker: dispatch to the main thread and use MainThreadMarker::new().expect(..)' "$file"
    banned '(^|[^A-Za-z0-9_])Hash(Map|Set)([^A-Za-z0-9_]|$)' 'FxHash for maps, xxh3 for content' \
        'std HashMap/HashSet: use rustc_hash::FxHashMap / FxHashSet' "$file"
    banned 'DefaultHasher|RandomState' 'FxHash for maps, xxh3 for content' \
        'SipHash hasher: content hashing uses xxhash_rust::xxh3::Xxh3' "$file"
    confined 'inline\(always\)' 'Inline attributes' \
        '#[inline(always)] outside the one measured site' "$INLINE_ALWAYS_SITES" "$file"
    findings=$(used_strays "$file")
    [ -z "$findings" ] || report 'A #[used] static lives in the Win32 arm' "$USED_MESSAGE" "$findings"
    confined '^[ \t]*static .*: *OnceLock' 'LazyLock over OnceLock' \
        'OnceLock static outside the runtime-argument sites' "$ONCELOCK_SITES" "$file"
    confined '#\[allow\(' 'Warning suppressions' \
        'lint suppression outside the three accepted per-site exceptions' "$ALLOW_SITES" "$file"
    case $file in
    "$E2E_TESTS_DIR"/*.rs)
        banned "$E2E_SPAWN" 'Every end-to-end test names itself' "$E2E_SPAWN_MESSAGE" "$file"
        ;;
    esac
    if printf '%s\n' "$file" | grep -qE "$APP_POINTER_FILES" && [ "$file" != "$APP_POINTER_EXEMPT" ]; then
        findings=$(app_pointer_derefs "$file")
        [ -z "$findings" ] || report "An application's pointer promises no alignment" \
            'typed access to an entry point pointer parameter: use ValueIn, OutPtr, slice_from_caller or slice_to_caller' \
            "$findings"
        banned "$APP_POINTER_INPTR" "An application's pointer promises no alignment" \
            "$APP_POINTER_INPTR_MESSAGE" "$file"
    fi
    if printf '%s\n' "$file" | grep -qE "$PLATFORM_FILES" && ! printf '%s\n' "$file" | grep -qE "$PLATFORM_HOME"; then
        findings=$(platform_split "$file")
        [ -z "$findings" ] || report 'Win32 stays behind platform.rs' \
            'Win32 import or platform cfg outside platform.rs and platform/' "$findings"
    fi
    case $file in
    "$HOST_DIR"/*.rs)
        if ! printf '%s\n' "$file" | grep -qE "$HOST_HOME"; then
            findings=$(host_split "$file")
            [ -z "$findings" ] || report 'The unix crate picks its host in macdrv.rs' \
                'native_d3d cfg outside metal/macdrv.rs and lib.rs' "$findings"
        fi
        ;;
    esac
    case $file in
    "$TESTS_DIR"/*.rs)
        if ! printf '%s\n' "$file" | grep -qE "$TESTS_CFG_HOME"; then
            findings=$(tests_os_cfg "$file")
            [ -z "$findings" ] || report 'The test crate picks its platform in platform.rs' \
                'OS cfg outside src/platform.rs, src/platform/ and tests/e2e/main.rs' "$findings"
        fi
        if ! printf '%s\n' "$file" | grep -qE "$TESTS_IMPORT_HOME"; then
            findings=$(tests_imports "$file")
            [ -z "$findings" ] || report 'The test crate picks its platform in platform.rs' \
                'foreign import outside src/platform/, tests/e2e/win32/, the binaries of their own, examples/ and build.rs' \
                "$findings"
        fi
        if printf '%s\n' "$file" | grep -E "$TESTS_PORTABLE" | grep -qvE "$TESTS_PLATFORM_TREES"; then
            findings=$(tests_os_use "$file")
            [ -z "$findings" ] || report 'The test crate picks its platform in platform.rs' \
                "$TESTS_OS_USE_MESSAGE" "$findings"
        fi
        ;;
    esac
    if ! printf '%s\n' "$file" | grep -qE "$THREAD_SPAWN_EXEMPT"; then
        findings=$(thread_strays "$file")
        [ -z "$findings" ] || report "The native crate's threads state their scheduling class" \
            "$THREAD_SPAWN_MESSAGE" "$findings"
    fi
    case $file in
    windows/*.rs)
        if ! printf '%s\n' "$file" | grep -qE "$PE_JOIN_EXEMPT"; then
            banned "$PE_JOIN" 'The PE side waits for its threads, it never joins them' \
                "$PE_JOIN_MESSAGE" "$file"
        fi
        ;;
    esac

    exit $status
    ;;
-h | --help)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
esac

# --- whole-tree audit --------------------------------------------------------

set -- $(git ls-files '*.rs')

findings=$(doc_shape "$@")
if [ -n "$findings" ]; then
    report 'Doc comments' \
        "doc-comment shape: $(printf '%s\n' "$findings" | wc -l | tr -d ' ') findings" \
        "$findings"
fi

findings=$(inline_tests "$@")
if [ -n "$findings" ]; then
    report 'Unit tests live in <stem>/tests.rs' \
        "inline test module: declare it as 'mod tests;' and move the body to <stem>/tests.rs" \
        "$findings"
fi

# shellcheck disable=SC2086
findings=$(api_lock_first $API_LOCK_FILES)
if [ -n "$findings" ]; then
    report 'Every device entry point holds the API lock' \
        'entry point outside the device API lock: `let _api = ...;` must be its first statement' \
        "$findings"
fi

drift=$(derive_scan "$@" | diff "$INVENTORY" - || true)
if [ -n "$drift" ]; then
    report 'No default Copy / Clone on aggregate structs' \
        "derive inventory drift (< committed, > working tree). A Clone/Copy derive needs a concrete callsite; record it with scripts/audit.sh --update-derives" \
        "$drift"
fi

banned 'pub\(crate\)' 'No pub(crate) — use module hierarchy' \
    'pub(crate) visibility' "$@"
banned 'extern "stdcall"' 'extern "system" everywhere, not extern "stdcall"' \
    'extern "stdcall"' "$@"
banned 'msg_send!|(^|[^_A-Za-z0-9])class!\(|sel!\(' 'No raw msg_send! — use typed objc2-* bindings' \
    'untyped Obj-C selector' "$@"
banned 'MainThreadMarker::new_unchecked' 'AppKit work runs on the main thread' \
    'unchecked MainThreadMarker: dispatch to the main thread and use MainThreadMarker::new().expect(..)' "$@"
banned '(^|[^A-Za-z0-9_])Hash(Map|Set)([^A-Za-z0-9_]|$)' 'FxHash for maps, xxh3 for content' \
    'std HashMap/HashSet: use rustc_hash::FxHashMap / FxHashSet' "$@"
banned 'DefaultHasher|RandomState' 'FxHash for maps, xxh3 for content' \
    'SipHash hasher: content hashing uses xxhash_rust::xxh3::Xxh3' "$@"

confined 'inline\(always\)' 'Inline attributes' \
    '#[inline(always)] outside the one measured site' "$INLINE_ALWAYS_SITES" "$@"
findings=$(used_strays "$@")
[ -z "$findings" ] || report 'A #[used] static lives in the Win32 arm' "$USED_MESSAGE" "$findings"
confined '^[ \t]*static .*: *OnceLock' 'LazyLock over OnceLock' \
    'OnceLock static outside the runtime-argument sites' "$ONCELOCK_SITES" "$@"
confined '#\[allow\(' 'Warning suppressions' \
    'lint suppression outside the three accepted per-site exceptions' "$ALLOW_SITES" "$@"

e2e_tests=$(git ls-files "$E2E_TESTS_DIR/*.rs" || true)
if [ -n "$e2e_tests" ]; then
    # shellcheck disable=SC2086
    banned "$E2E_SPAWN" 'Every end-to-end test names itself' "$E2E_SPAWN_MESSAGE" $e2e_tests
fi

spawn_sources=$(git ls-files '*.rs' | grep -vE "$THREAD_SPAWN_EXEMPT" || true)
if [ -n "$spawn_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(thread_strays $spawn_sources)
    if [ -n "$findings" ]; then
        report "The native crate's threads state their scheduling class" "$THREAD_SPAWN_MESSAGE" "$findings"
    fi
fi

pe_sources=$(git ls-files 'windows/*.rs' | grep -vE "$PE_JOIN_EXEMPT" || true)
if [ -n "$pe_sources" ]; then
    # shellcheck disable=SC2086
    banned "$PE_JOIN" 'The PE side waits for its threads, it never joins them' \
        "$PE_JOIN_MESSAGE" $pe_sources
fi

app_sources=$(git ls-files 'windows/*.rs' | grep -E "$APP_POINTER_FILES" | grep -vxF "$APP_POINTER_EXEMPT" || true)
if [ -n "$app_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(app_pointer_derefs $app_sources)
    if [ -n "$findings" ]; then
        report "An application's pointer promises no alignment" \
            'typed access to an entry point pointer parameter: use ValueIn, OutPtr, slice_from_caller or slice_to_caller' \
            "$findings"
    fi
    # shellcheck disable=SC2086
    banned "$APP_POINTER_INPTR" "An application's pointer promises no alignment" \
        "$APP_POINTER_INPTR_MESSAGE" $app_sources
fi

shared_sources=$(git ls-files 'windows/*.rs' | grep -E "$PLATFORM_FILES" | grep -vE "$PLATFORM_HOME" || true)
if [ -n "$shared_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(platform_split $shared_sources)
    if [ -n "$findings" ]; then
        report 'Win32 stays behind platform.rs' \
            'Win32 import or platform cfg outside platform.rs and platform/' \
            "$findings"
    fi
fi

host_sources=$(git ls-files "$HOST_DIR/*.rs" | grep -vE "$HOST_HOME" || true)
if [ -n "$host_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(host_split $host_sources)
    if [ -n "$findings" ]; then
        report 'The unix crate picks its host in macdrv.rs' \
            'native_d3d cfg outside metal/macdrv.rs and lib.rs' \
            "$findings"
    fi
fi

tests_sources=$(git ls-files "$TESTS_DIR/*.rs" | grep -vE "$TESTS_CFG_HOME" || true)
if [ -n "$tests_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(tests_os_cfg $tests_sources)
    if [ -n "$findings" ]; then
        report 'The test crate picks its platform in platform.rs' \
            'OS cfg outside src/platform.rs, src/platform/ and tests/e2e/main.rs' \
            "$findings"
    fi
fi

tests_sources=$(git ls-files "$TESTS_DIR/*.rs" | grep -vE "$TESTS_IMPORT_HOME" || true)
if [ -n "$tests_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(tests_imports $tests_sources)
    if [ -n "$findings" ]; then
        report 'The test crate picks its platform in platform.rs' \
            'foreign import outside src/platform/, tests/e2e/win32/, the binaries of their own, examples/ and build.rs' \
            "$findings"
    fi
fi

tests_sources=$(git ls-files "$TESTS_DIR/*.rs" | grep -E "$TESTS_PORTABLE" | grep -vE "$TESTS_PLATFORM_TREES" || true)
if [ -n "$tests_sources" ]; then
    # shellcheck disable=SC2086
    findings=$(tests_os_use $tests_sources)
    if [ -n "$findings" ]; then
        report 'The test crate picks its platform in platform.rs' "$TESTS_OS_USE_MESSAGE" "$findings"
    fi
fi

modules=$(git ls-files '*/mod.rs' || true)
if [ -n "$modules" ]; then
    report 'Module style: foo.rs + foo/, not foo/mod.rs' 'mod.rs file' "$modules"
fi

findings=$(coverage_matrix)
if [ -n "$findings" ]; then
    report 'End-to-end tests are listed in COVERAGE.md' \
        "end-to-end coverage table drift: every test file under $COVERAGE_TESTS needs a row in $COVERAGE, keyed by its path under e2e/ (or under $COVERAGE_TESTS for a binary of its own), and every row needs its file" \
        "$findings"
fi

# --- release hygiene ---------------------------------------------------------
#
# The repository is public. These rules were written down long before anything
# ran them, and every one of them had drifted by the time it was checked: the
# source described private work, cited the upstream test suite as if the reader
# could open it, and narrated its own development history.

RELEASE=$(git ls-files '*.rs' '*.m' '*.msl' '*.md' '*.toml' '*.conf' Makefile |
    grep -v '^unix/conformance/' || true)

# shellcheck disable=SC2086
set -- $RELEASE

banned_in_comments 'dxvk|DXVK|dxmt|wined3d|wine3d|d9vk' \
    'Mechanical audit' \
    'reference to a competing D3D9 implementation — restate the contract in spec terms' "$@"

# Wine's d3d9 TEST suite, cited as provenance. A reader who clones this repo
# cannot open `device.c`, and the behavioural statement never needed it.
#
# Wine itself is fair game — this is the layer's host — so the net is drawn
# tight: the four d3d9 test-source stems, and a `test_*` name only when Wine is
# named on the same line. `server/thread.c` and a local `test_enable` binding
# both have to stay clean, and a wider pattern catches them.
banned_in_comments '(^|[^a-z_])(visual|device|stateblock|d3d9ex)\.c([^a-z]|$)|[Ww]ine.*\btest_[a-z_]{3,}|\btest_[a-z_]{3,}.*[Ww]ine' \
    'Mechanical audit' \
    'Wine test-file citation outside unix/conformance — keep the behaviour, drop the citation' "$@"

# Private development context: a reverse-engineered third-party DLL, and private
# shorthand for hardware that came up while debugging.
banned_in_comments 'reference perf DLL|reference.s x87|shim math kernel|\bFTV\b' \
    'Mechanical audit' \
    'reference to private (non-public) work — keep the technical claim, drop the provenance' "$@"

# The source is not a changelog. "commit" must be followed by an actual hash to
# count — otherwise "see committed state" reads as a reference to a commit.
banned_in_comments '\bbit us\b|[Uu]ntil commit|commit [0-9a-f]{7,}|20[0-9][0-9]-[01][0-9]-[0-3][0-9]' \
    'Mechanical audit' \
    'incident provenance — state the invariant, not the history that produced it' "$@"

banned_in_comments '[Cc]laude|[Aa]nthropic|Copilot|ChatGPT|generated with|(project|feedback)_[a-z0-9_]{4,}' \
    'Mechanical audit' \
    'tooling signal or internal note reference' "$@"

banned_in_comments '/Users/' \
    'Mechanical audit' \
    'absolute personal path' "$@"

if [ $status -eq 0 ]; then
    printf 'audit: clean (%d files)\n' "$(git ls-files '*.rs' | wc -l | tr -d ' ')"
fi
exit $status
