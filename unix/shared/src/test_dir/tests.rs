//! Unit tests for the directory a test gets: its own, and gone afterwards.

use std::{fs, panic, path::PathBuf};

use super::TestDir;

#[test]
fn two_of_one_name_are_apart_and_go_with_what_is_in_them() {
    let (one, two) = (TestDir::new("test-dir"), TestDir::new("test-dir"));
    assert_ne!(&*one, &*two);
    fs::create_dir(one.join("inner")).expect("a directory inside");
    fs::write(one.join("inner").join("file"), "text").expect("a file inside");
    let paths = [one.to_path_buf(), two.to_path_buf()];
    drop((one, two));
    assert!(paths.iter().all(|path| !path.exists()), "{paths:?}");
}

#[test]
fn a_failed_assertion_removes_it() {
    let mut path = PathBuf::new();
    let failed = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let dir = TestDir::new("test-dir-failed");
        path = dir.to_path_buf();
        assert!(!dir.exists(), "on purpose");
    }));
    assert!(failed.is_err());
    assert!(!path.as_os_str().is_empty());
    assert!(!path.exists(), "{}", path.display());
}
