use std::sync::Arc;

use super::{GuestPageLease, LeaseOnlyPages};
use crate::{
    page_box::{PAGE_SIZE, PageBox, PageBoxRead, PageSource, deferred_frees},
    page_box_pool::PageBoxPool,
};

#[test]
fn read_handoff_never_exposes_zero_before_native_read_ends() {
    let original = Arc::new(PageBox::new_zeroed(7));
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&original)));
    assert!(original.has_readers());
    assert!(!lease.maintain());
    assert!(original.has_readers());
    let descriptor = lease.descriptor();
    // SAFETY: lease retains the original read and all cells, with exactly one native adoption.
    let native_read = unsafe { descriptor.adopt_read() }.expect("native read");
    assert!(original.has_readers());
    assert!(!lease.maintain());
    assert!(original.has_readers());
    let cached_wrapper = Arc::clone(native_read.backing());
    drop(native_read);
    assert!(!original.has_readers());
    assert!(!lease.maintain());
    assert_eq!(cached_wrapper.as_ptr(), original.as_ptr());
    drop(cached_wrapper);
    assert!(lease.maintain());
}

#[test]
fn cached_native_ownership_keeps_original_owner_alive() {
    let original = Arc::new(PageBox::new_zeroed(4));
    let weak = Arc::downgrade(&original);
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(original));
    let descriptor = lease.descriptor();
    // SAFETY: the retained lease grants exactly one native read handoff.
    let read = unsafe { descriptor.adopt_read() }.expect("native read");
    let native = Arc::clone(read.backing());
    assert!(!lease.maintain());
    drop(read);
    assert!(!native.has_readers());
    assert!(weak.upgrade().is_some());
    assert!(!lease.maintain());
    drop(native);
    assert!(lease.maintain());
    drop(lease);
    assert!(weak.upgrade().is_none());
}

#[test]
fn rejection_releases_unacquired_read_and_ownership() {
    let original = Arc::new(PageBox::new_zeroed(4));
    let weak = Arc::downgrade(&original);
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&original)));
    let descriptor = lease.descriptor();
    // SAFETY: the descriptor was not adopted, and this is its sole terminal consumer.
    unsafe { descriptor.cancel_unadopted() }.expect("cancel descriptor");
    assert!(lease.maintain());
    assert!(!original.has_readers());
    drop(original);
    drop(lease);
    assert!(weak.upgrade().is_none());
}

#[test]
fn failed_frame_admission_can_cancel_from_pe() {
    let original = Arc::new(PageBox::new_zeroed(4));
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&original)));
    // SAFETY: no descriptor reached native code.
    unsafe { lease.cancel_unadopted() };
    assert!(!original.has_readers());
    assert!(lease.maintain());
}

#[test]
fn native_pool_rejects_borrowed_guest_allocation() {
    let pool = PageBoxPool::new(PAGE_SIZE * 2);
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::new(PageBox::new_zeroed(12))));
    let descriptor = lease.descriptor();
    // SAFETY: the lease retains the original read and cells for one native adoption.
    let read = unsafe { descriptor.adopt_read() }.expect("native read");
    assert!(!lease.maintain());
    let native = Arc::clone(read.backing());
    drop(read);
    let native = Arc::try_unwrap(native).unwrap_or_else(|_| panic!("sole native cached owner"));
    assert!(!native.is_from(PageSource::Global));
    let returned = pool
        .recycle(native)
        .expect("guest allocations cannot enter native pool");
    assert!(!lease.maintain());
    drop(returned);
    assert!(lease.maintain());
}

#[test]
fn invalid_descriptor_does_not_publish_completion() {
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::new(PageBox::new_zeroed(4))));
    let mut descriptor = lease.descriptor();
    descriptor.logical_len = descriptor.padded_len + 1;
    // SAFETY: retained cells are valid, and the invalid range is rejected without dereferencing.
    assert!(unsafe { descriptor.adopt_read() }.is_err());
    assert!(!lease.maintain());
    // SAFETY: failed adoption never constructed a native owner.
    unsafe { lease.cancel_unadopted() };
    assert!(lease.maintain());
}

fn retire_pooled_lease(
    mut lease: GuestPageLease,
    cells: &crate::guest_completions::CompletionPool,
) {
    // SAFETY: this fixture retains the original allocation until the unique native owner drops.
    let native = unsafe { lease.descriptor().adopt_read() }.expect("native owner");
    assert!(!lease.maintain());
    drop(native);
    cells.drain(
        &mut crate::guest_completions::CompletionDrain::default(),
        16,
        |_| {},
    );
    assert!(lease.maintain());
    cells.recycle(lease.into_slot().expect("pooled completion"));
}

/// The lease of a read back's destination keeps the pages without counting as a reader.
#[test]
fn an_owner_lease_keeps_released_pages_until_the_native_owner_ends() {
    let cells = crate::guest_completions::CompletionPool::new();
    let mut cursor = crate::guest_completions::CompletionDrain::default();
    let pages = Arc::new(PageBox::new_zeroed(PAGE_SIZE));
    let weak = Arc::downgrade(&pages);
    let mut lease = GuestPageLease::for_owner_pooled(Arc::clone(&pages), &cells);
    let descriptor = lease.descriptor();
    // SAFETY: the lease retains the pages and its cell; a rejected adoption takes nothing.
    let refused = unsafe { descriptor.adopt_read() }.is_err();
    assert!(refused, "no read to take");
    // SAFETY: as above, and the only adoption.
    let native = unsafe { descriptor.adopt_owner() }.expect("native owner");
    assert_eq!(native.as_ptr(), pages.as_ptr());
    assert!(!pages.has_readers(), "a write stays in place");
    drop(pages);
    cells.drain(&mut cursor, 16, |_| {});
    assert!(!lease.maintain(), "the wrapper may still be there");
    assert!(weak.upgrade().is_some());
    drop(native);
    cells.drain(&mut cursor, 16, |_| {});
    assert!(lease.maintain());
    cells.recycle(lease.into_slot().expect("pooled completion"));
    assert!(weak.upgrade().is_none(), "the pages went with the lease");
}

#[test]
fn an_owner_adoption_refuses_a_lease_with_a_read() {
    let mut lease = GuestPageLease::for_read(PageBoxRead::new(Arc::new(PageBox::new_zeroed(4))));
    // SAFETY: the lease retains its cells; a rejected adoption takes nothing.
    assert!(unsafe { lease.descriptor().adopt_owner() }.is_err());
    // SAFETY: no native owner was made.
    unsafe { lease.cancel_unadopted() };
    assert!(lease.maintain());
}

#[test]
fn shared_page_lease_preserves_other_owners_and_readers() {
    for hold_read in [false, true] {
        let cells = crate::guest_completions::CompletionPool::new();
        let external = Arc::new(PageBox::new_zeroed(12));
        let lease =
            GuestPageLease::for_read_pooled(PageBoxRead::new(Arc::clone(&external)), &cells, None);
        let read = hold_read.then(|| PageBoxRead::new(Arc::clone(&external)));
        retire_pooled_lease(lease, &cells);
        assert_eq!(Arc::strong_count(&external), if hold_read { 2 } else { 1 });
        assert_eq!(external.has_readers(), hold_read);
        drop(read);
        assert!(!external.has_readers());
    }
}

/// A pooled lease of `owner`'s pages that offers them to `pages` at retirement.
fn staging_lease(
    owner: &Arc<PageBox>,
    cells: &crate::guest_completions::CompletionPool,
    pages: &'static PageBoxPool,
) -> GuestPageLease {
    GuestPageLease::for_read_pooled(PageBoxRead::new(Arc::clone(owner)), cells, Some(pages))
}

#[test]
fn a_retired_lease_parks_staging_the_texture_released_before_it() {
    let cells = crate::guest_completions::CompletionPool::new();
    let pages = Box::leak(Box::new(PageBoxPool::new(usize::MAX)));
    let texture = Arc::new(PageBox::new_uninit(3 * PAGE_SIZE));
    let (address, generation) = (texture.as_ptr(), texture.generation());
    let mut lease = staging_lease(&texture, &cells, pages);
    // SAFETY: the lease retains the allocation and cells until the native read drops.
    let native = unsafe { lease.descriptor().adopt_read() }.expect("native read");
    assert!(
        !pages.recycle_staging(texture),
        "the texture's release leaves the pages with the lease"
    );
    assert!(
        pages.take_parked(3 * PAGE_SIZE).is_none(),
        "no create can take pages native code still reads"
    );
    assert!(!lease.maintain());
    drop(native);
    cells.drain(
        &mut crate::guest_completions::CompletionDrain::default(),
        16,
        |_| {},
    );
    assert!(lease.maintain());
    cells.recycle(lease.into_slot().expect("pooled completion"));
    assert_eq!(pages.staging_bytes(), 3 * PAGE_SIZE);
    let reused = pages
        .take_parked(3 * PAGE_SIZE)
        .expect("parked at retirement");
    assert_eq!(reused.as_ptr(), address);
    assert_eq!(reused.generation(), generation);
    assert!(!reused.has_readers());
}

#[test]
fn a_retired_lease_leaves_refused_staging_to_a_present() {
    let cells = crate::guest_completions::CompletionPool::new();
    let full = Box::leak(Box::new(PageBoxPool::new(0)));
    let texture = Arc::new(PageBox::new_uninit(PAGE_SIZE));
    let lease = staging_lease(&texture, &cells, full);
    drop(texture);
    retire_pooled_lease(lease, &cells);
    assert_eq!(full.staging_bytes(), 0);
    assert_eq!(deferred_frees().bytes(), PAGE_SIZE, "not freed by the pass");
    deferred_frees().free_for_present();
    assert_eq!(deferred_frees().bytes(), 0);
}

#[test]
fn a_retired_lease_leaves_staging_the_texture_still_owns() {
    let cells = crate::guest_completions::CompletionPool::new();
    let pages = Box::leak(Box::new(PageBoxPool::new(usize::MAX)));
    let texture = Arc::new(PageBox::new_uninit(PAGE_SIZE));
    retire_pooled_lease(staging_lease(&texture, &cells, pages), &cells);
    assert_eq!(pages.staging_bytes(), 0);
    assert_eq!(Arc::strong_count(&texture), 1);
    assert!(!texture.has_readers());
    assert!(
        pages.recycle_staging(texture),
        "the texture's release parks it"
    );
    assert_eq!(pages.staging_bytes(), PAGE_SIZE);
}

#[test]
fn an_unacknowledged_lease_never_offers_its_pages() {
    let cells = crate::guest_completions::CompletionPool::new();
    let pages = Box::leak(Box::new(PageBoxPool::new(usize::MAX)));
    let texture = Arc::new(PageBox::new_uninit(PAGE_SIZE));
    let lease = staging_lease(&texture, &cells, pages);
    drop(texture);
    // Neither acknowledgment arrived, so the owner drops instead of parking.
    drop(lease.into_slot());
    assert_eq!(pages.staging_bytes(), 0);
    assert!(pages.take_parked(PAGE_SIZE).is_none());
}

fn lease_only_bytes(leases: &[&GuestPageLease]) -> u64 {
    let mut tally = LeaseOnlyPages::default();
    for lease in leases {
        tally.add(lease);
    }
    tally.bytes()
}

/// Staging a texture still holds is the texture's; once it lets go, the leases' alone.
///
/// Two uploads of one level share its allocation, which counts once, and a
/// lease whose read native acquisition already released still keeps it.
#[test]
fn lease_only_pages_count_staging_the_texture_let_go_of_once() {
    let texture = Arc::new(PageBox::new_uninit(3 * PAGE_SIZE));
    let mut first = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&texture)));
    let second = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&texture)));
    let other = Arc::new(PageBox::new_uninit(PAGE_SIZE));
    let unrelated = GuestPageLease::for_read(PageBoxRead::new(Arc::clone(&other)));
    assert_eq!(
        lease_only_bytes(&[&first, &second, &unrelated]),
        0,
        "the textures still hold both allocations"
    );

    drop(texture);
    assert_eq!(
        lease_only_bytes(&[&first, &second, &unrelated]),
        3 * PAGE_SIZE as u64,
        "the released staging counts once for its two leases"
    );
    assert_eq!(
        lease_only_bytes(&[&first]),
        0,
        "a tally that misses one of the leases cannot claim the allocation"
    );

    // SAFETY: the lease retains the original read and all cells, with exactly one adoption.
    let native = unsafe { first.descriptor().adopt_read() }.expect("native read");
    assert!(!first.maintain(), "the native read still holds the pages");
    assert_eq!(
        lease_only_bytes(&[&first, &second, &unrelated]),
        3 * PAGE_SIZE as u64,
        "a lease whose read was released after acquisition still keeps the pages"
    );
    drop(native);
    drop(other);
    assert_eq!(
        lease_only_bytes(&[&first, &second, &unrelated]),
        4 * PAGE_SIZE as u64
    );
}
