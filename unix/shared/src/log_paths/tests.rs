//! File names of one process's log and traces.
//!
//! They share the `<stem>-<pid>` prefix, so a process's traces sort next to its log; the
//! trace index is the only difference. Each name reads back to its stem, and a name of any
//! other shape to none.

use super::{log_file_name, log_file_stem, trace_file_name, trace_file_stem};

#[test]
fn log_and_trace_names_share_the_process_prefix() {
    assert_eq!(log_file_name("hl2", 1234), "hl2-1234.log");
    assert_eq!(trace_file_name("hl2", 1234, 1), "hl2-1234-1.gputrace");
    assert!(trace_file_name("hl2", 1234, 7).starts_with("hl2-1234-"));
}

#[test]
fn every_name_reads_back_to_its_stem() {
    for stem in ["hl2", "game-2", "My.Game", "a-1-2", "e2e-23773a72b8041873"] {
        assert_eq!(log_file_stem(&log_file_name(stem, 1234)), Some(stem));
        assert_eq!(trace_file_stem(&trace_file_name(stem, 1234, 3)), Some(stem));
    }
}

#[test]
fn a_name_of_another_shape_has_no_stem() {
    for name in [
        "server.log",
        "game-.log",
        "game-12a.log",
        "game-12.LOG",
        "game-12.log.old",
        "game-+12.log",
        "game-12-3.gputrace",
    ] {
        assert_eq!(log_file_stem(name), None, "{name}");
    }
    // `game-12-3.log` is a log of the executable `game-12`.
    assert_eq!(log_file_stem("game-12-3.log"), Some("game-12"));
    for name in [
        "capture.gputrace",
        "game-12.gputrace",
        "game-x-1.gputrace",
        "game-12-.gputrace",
        "game-12-1.GPUTRACE",
        "game-12-1.log",
    ] {
        assert_eq!(trace_file_stem(name), None, "{name}");
    }
}
