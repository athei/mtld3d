//! Unit tests for what a stall record reads out of the tools' listings.

use std::{
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

use super::{
    RELEASE, RESIZE, SPINDUMP_LIMIT, group_members, is_deadlock, open_layer_logs, refused_target,
    spindump, spindump_targets, spindump_turn, title, without_refused,
};

/// The deadlock as `spindump` showed it on a CI machine, cut down to the threads in it.
///
/// Process 8684 holds the locks; 8672 waits for one of them.
const DEADLOCK: &str = include_str!("../../tests/fixtures/paravirtual-deadlock.txt");

/// Takes the arguments of `spindump` and, like it, samples nothing when one target is `$GONE`.
const STAND_IN: &str = r#"
targets=$1
shift 4
while [ "$1" = -proc ]; do targets="$targets $2"; shift 2; done
for target in $targets; do
    case " $GONE " in *" $target "*)
        echo "Cannot find process with pid or partial name $target" >&2
        exit 1 ;;
    esac
done
echo "sampled $targets, then $*"
"#;

/// What the record holds of `spindump` for the group 42 and 43 when `gone` are not there.
fn stacks_without(gone: &str, time: Duration) -> String {
    let members = ["42".to_owned(), "43".to_owned()];
    let mut targets = spindump_targets("42", &members);
    without_refused(&mut targets, Instant::now() + time, |targets| {
        let real = spindump(targets, Path::new("/logs/42.spindump"));
        let mut stand_in = Command::new("/bin/sh");
        stand_in.args(["-c", STAND_IN, "spindump"]);
        // Past `-n` and the program that `sudo` runs.
        stand_in.args(real.get_args().skip(2)).env("GONE", gone);
        stand_in
    })
}

#[test]
fn the_group_is_told_by_the_third_column() {
    let listing = "  PID  PPID  PGID STAT  ELAPSED COMMAND\n\
                   42     1    42 Ss   02:00 e2e\n\
                   43    42    42 S    01:58 child 42\n\
                   44    42    44 S    01:58 left the group\n\
                  420     1   420 S    01:58 another\n";
    assert_eq!(group_members(listing, 42), ["42", "43"]);
}

#[test]
fn only_files_named_as_layer_logs_are_taken() {
    let listing = "p43\nfcwd\nn/tmp/work-1.log/dir\nf3\nn/private/tmp/a b/burst-43.log\n\
                   f4\nn/tmp/other.log\nf5\nnlocalhost:80\nf6\nn/tmp/burst-43.stderr\n";
    assert_eq!(
        open_layer_logs(listing).collect::<Vec<_>>(),
        [PathBuf::from("/private/tmp/a b/burst-43.log")]
    );
}

#[test]
fn spindump_is_kept_to_the_group_and_the_system_and_ends_itself() {
    let targets = spindump_targets("42", &["42".to_owned(), "43".to_owned()]);
    assert_eq!(
        title(&spindump(&targets, Path::new("/logs/42.spindump"))),
        "sudo -n /usr/sbin/spindump 42 1 100 -onlyTarget -proc 43 -proc WindowServer \
         -proc 0 -noBinary -stdout -timelimit 15 -o /logs/42.spindump"
    );
}

#[test]
fn a_target_spindump_refuses_does_not_cost_the_others_stacks() {
    let rest = "then -noBinary -stdout -timelimit 15 -o /logs/42.spindump\n";
    let refusal = "Cannot find process with pid or partial name";
    let time = SPINDUMP_LIMIT * 2;
    assert_eq!(
        stacks_without("", time),
        format!("sampled 42 43 WindowServer 0, {rest}")
    );
    assert_eq!(
        stacks_without("0", time),
        format!("{refusal} 0\nsampled 42 43 WindowServer, {rest}")
    );
    assert_eq!(
        stacks_without("42 WindowServer", time),
        format!("{refusal} 42\n{refusal} WindowServer\nsampled 43 0, {rest}")
    );
}

#[test]
fn a_refusal_names_its_target_in_both_wordings() {
    let targets = ["42", "43", "WindowServer"].map(str::to_owned);
    for word in ["partial", "exact"] {
        let refusal = |name| format!("\nCannot find process with pid or {word} name {name}\n");
        assert_eq!(refused_target(&refusal("43"), &targets), Some(1));
        assert_eq!(refused_target(&refusal("WindowServer"), &targets), Some(2));
        assert_eq!(refused_target(&refusal("4"), &targets), None);
    }
    assert_eq!(
        refused_target("sudo: a password is required\n", &targets),
        None
    );
}

/// [`DEADLOCK`] without the lines that contain `frame`.
fn deadlock_without(frame: &str) -> String {
    DEADLOCK
        .lines()
        .filter(|line| !line.contains(frame))
        .fold(String::new(), |text, line| text + line + "\n")
}

#[test]
fn both_sides_of_the_paravirtual_drivers_deadlock_are_needed() {
    let group = ["8670", "8672", "8684"].map(str::to_owned);
    assert!(is_deadlock(DEADLOCK, &group));
    for frame in [RESIZE, RELEASE] {
        assert!(DEADLOCK.contains(frame), "{frame}");
        assert!(!is_deadlock(&deadlock_without(frame), &group), "{frame}");
    }
}

#[test]
fn a_side_of_the_deadlock_seen_in_some_samples_only_does_not_count() {
    let group = ["8684".to_owned()];
    for frame in [RESIZE, RELEASE, "waiting for load [8684] thread 0x663d"] {
        let passing = DEADLOCK
            .lines()
            .map(|line| {
                if line.contains(frame) {
                    line.replacen("*11 ", "*1 ", 1)
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_ne!(passing, DEADLOCK.trim_end(), "{frame}");
        assert!(!is_deadlock(&passing, &group), "{frame}");
    }
}

#[test]
fn the_completion_thread_has_to_wait_for_the_thread_in_resize() {
    let group = ["8672".to_owned(), "8684".to_owned()];
    let (before, completion) = DEADLOCK
        .split_once("\"IOGPU Completion\"")
        .expect("the thread is there");
    for holder in ["load [8672] thread 0x6622", "load [8684] thread 0x663"] {
        let other = completion.replace("load [8684] thread 0x663d", holder);
        let other = format!("{before}\"IOGPU Completion\"{other}");
        assert!(!is_deadlock(&other, &group), "{holder}");
    }
}

#[test]
fn each_side_of_the_deadlock_counts_only_in_its_own_thread() {
    let group = ["8684".to_owned()];
    assert!(is_deadlock(DEADLOCK, &group));
    // The process in `resize` is not one of the group.
    assert!(!is_deadlock(DEADLOCK, &["8672".to_owned()]));
    assert!(!is_deadlock(DEADLOCK, &["868".to_owned()]));
    let other_thread = DEADLOCK.replace("\"IOGPU Completion\"", "\"IOGPU Submission\"");
    assert!(!is_deadlock(&other_thread, &group));
    let other_process = DEADLOCK.replace("kernel_task [0]", "load [8690]");
    assert!(!is_deadlock(&other_process, &group));
}

#[test]
fn spindump_is_not_repeated_without_time_for_it() {
    assert_eq!(
        stacks_without("0", SPINDUMP_LIMIT / 2),
        "Cannot find process with pid or partial name 0\n\
         [e2e] not repeated without it: no time was left\n"
    );
}

#[test]
fn a_second_spindump_gets_no_turn_until_the_first_is_over() {
    let path = std::env::temp_dir().join(format!("mtld3d-e2e-turn-{}", std::process::id()));
    let first = spindump_turn(&path).expect("nobody has the turn");
    assert!(spindump_turn(&path).is_err());
    drop(first);
    assert!(spindump_turn(&path).is_ok());
    std::fs::remove_file(path).expect("the lock file is there");
}
