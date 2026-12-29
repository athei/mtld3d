use std::{
    cell::Cell,
    ptr::NonNull,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use block2::RcBlock;
use mtld3d_core::{
    encoder_packet::NativeVbibRetention,
    guest_completions::{CompletionDrain, CompletionPool},
    guest_pages::{GuestOwnedPageLease, GuestPageLease},
    ids::{BufferId, TextureId},
    page_box::PageBox,
};
use mtld3d_shared::{
    mtl::{DestroyKind, PixelFormat},
    mtl_handle::MetalHandle,
    texture_views::TextureViews,
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::{NSObjectProtocol, ProtocolObject},
};
use objc2_metal::{MTLBuffer, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};

use super::{
    super::{
        BufferGpuState, ColorReadback, FrameEncoder, PendingResourceRetention, retire_blit_reads,
        tests::{
            encoder_with_record, level_pages, reset_test_frame, staged, upload_block, upload_level,
        },
    },
    BatchQueue, Destroyer, INLINE_HANDLES, RetainedPages, RetiredBatch, WAITING_HANDLES,
    destroy_resources_bulk,
};

/// `count` buffers whose handles carry their only retain.
fn buffers(device: &ProtocolObject<dyn MTLDevice>, count: usize) -> Vec<u64> {
    autoreleasepool(|_| {
        (0..count)
            .map(|_| {
                let buffer: Retained<ProtocolObject<dyn MTLBuffer>> = device
                    .newBufferWithLength_options(256, MTLResourceOptions::StorageModePrivate)
                    .expect("a private buffer");
                Retained::into_raw(buffer).cast::<core::ffi::c_void>() as u64
            })
            .collect()
    })
}

/// A batch of `count` handles nothing destroys, to fill a queue with.
fn placeholder(count: usize) -> RetiredBatch {
    RetiredBatch {
        buffers: vec![0; count],
        ..RetiredBatch::default()
    }
}

/// A small batch is gone when the call returns, and starts no thread; one more handle starts it.
#[test]
fn only_a_batch_over_the_threshold_leaves_the_calling_thread() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let pages = Arc::new(PageBox::new_zeroed(1));
    let mut destroyer = Destroyer::new(0);
    destroyer.destroy(RetiredBatch {
        buffers: buffers(&device, INLINE_HANDLES),
        staging: vec![Arc::clone(&pages)],
        ..RetiredBatch::default()
    });
    assert!(destroyer.thread.is_none(), "destroyed by the caller");
    assert_eq!(destroyer.waiting(), 0);
    assert_eq!(Arc::strong_count(&pages), 1, "the pages went with it");

    destroyer.destroy(RetiredBatch {
        buffers: buffers(&device, INLINE_HANDLES + 1),
        staging: vec![Arc::clone(&pages)],
        ..RetiredBatch::default()
    });
    assert!(destroyer.thread.is_some(), "handed to the thread");
    destroyer.finish();
    assert_eq!(destroyer.waiting(), 0);
    assert_eq!(Arc::strong_count(&pages), 1);
}

/// The bytes of a batch leave the retention total only with its pages.
///
/// `finish` is what the cap relief waits on: after it the total no longer
/// holds the batch, and nothing holds its pages.
#[test]
fn finish_returns_the_pages_and_their_bytes() {
    const FREED: usize = 1000;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let retained = AtomicU64::new(7);
    let mut destroyer = Destroyer::new(core::ptr::from_ref(&retained) as u64);
    let pages = Arc::new(PageBox::new_zeroed(1));
    for _ in 0..3 {
        let count = INLINE_HANDLES * 4;
        retained.fetch_add((count * FREED) as u64, Ordering::AcqRel);
        destroyer.destroy(RetiredBatch {
            buffers: buffers(&device, count),
            pages: (0..count).map(|_| RetainedPages::Freed(FREED)).collect(),
            staging: vec![Arc::clone(&pages)],
            ..RetiredBatch::default()
        });
    }
    destroyer.finish();
    assert_eq!(retained.load(Ordering::Acquire), 7);
    assert_eq!(Arc::strong_count(&pages), 1);
}

/// Shutdown with batches under way destroys them and ends the thread; a later batch goes inline.
#[test]
fn shutting_down_destroys_what_still_waits() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let pages = Arc::new(PageBox::new_zeroed(1));
    let batch = |count| RetiredBatch {
        buffers: buffers(&device, count),
        staging: vec![Arc::clone(&pages)],
        ..RetiredBatch::default()
    };
    let mut destroyer = Destroyer::new(0);
    for _ in 0..4 {
        destroyer.destroy(batch(2000));
    }
    destroyer.shut_down();
    assert!(destroyer.thread.is_none());
    assert_eq!(Arc::strong_count(&pages), 1);
    destroyer.destroy(batch(2000));
    assert!(destroyer.thread.is_none(), "no thread starts again");
    assert_eq!(Arc::strong_count(&pages), 1);
}

/// The buffers and textures of a level, in the two drains that find them retired.
///
/// Each texture has a view, so the drains have 44000 and 12000 handles.
const LEVEL: [(usize, usize); 2] = [(35_000, 4_500), (10_000, 1_000)];

/// Two levels wait together; the queue still has a bound.
///
/// No thread takes from this queue, so every batch waits at once.
#[test]
fn the_queue_takes_two_levels_and_is_bounded() {
    let queue = BatchQueue::new();
    for (buffers, textures) in LEVEL.into_iter().chain(LEVEL) {
        let count = buffers + 2 * textures;
        assert!(queue.offer(placeholder(count)).is_ok(), "{count} handles");
    }
    let refused = queue
        .offer(placeholder(WAITING_HANDLES))
        .expect_err("over the bound");
    assert_eq!(refused.handles(), WAITING_HANDLES, "handed back whole");

    let empty = BatchQueue::new();
    assert!(
        empty.offer(placeholder(WAITING_HANDLES + 1)).is_ok(),
        "an empty queue takes a batch of any size"
    );
}

/// Bytes each buffer of [`retire_level`] counts toward the retention cap.
const RETIRED_BYTES: usize = 1000;

/// Queue `buffers` buffers and `textures` textures as retired by submission `seq`.
///
/// Each buffer stands for a released one whose backing is gone already and
/// whose length still counts. Returns the first buffer with a retain of the
/// test's own, which tells whether the encoder's was given back.
fn retire_level(
    enc: &mut FrameEncoder,
    device: &ProtocolObject<dyn MTLDevice>,
    (buffers, textures): (usize, usize),
    seq: u64,
) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>> {
    use mtld3d_shared::{
        TextureCreateDesc,
        mtl::{StorageMode, Swizzle, TextureCreateFlags, TextureUsage},
    };

    let desc = TextureCreateDesc {
        tex_id: 1,
        width: 16,
        height: 16,
        depth: 1,
        levels: 1,
        pixel_format: PixelFormat::Bgra8Unorm,
        storage_mode: StorageMode::Private,
        flags: TextureCreateFlags::empty(),
        swizzle_r: Swizzle::Red,
        swizzle_g: Swizzle::Green,
        swizzle_b: Swizzle::Blue,
        swizzle_a: Swizzle::Alpha,
        usage_flags: TextureUsage::empty(),
    };
    let entry = |kind, handle, page_box| PendingResourceRetention {
        kind,
        handle,
        page_box,
        staging_arc: None,
        seq,
        from_texture: false,
    };
    autoreleasepool(|_| {
        let mut first = None;
        for _ in 0..buffers {
            let buffer = device
                .newBufferWithLength_options(256, MTLResourceOptions::StorageModePrivate)
                .expect("a private buffer");
            first.get_or_insert_with(|| Retained::clone(&buffer));
            let handle = Retained::into_raw(buffer).cast::<core::ffi::c_void>() as u64;
            enc.add_retained_bytes(RETIRED_BYTES);
            enc.pending_resource_retention.push_back(entry(
                DestroyKind::Buffer,
                handle,
                Some(RetainedPages::Freed(RETIRED_BYTES)),
            ));
        }
        for _ in 0..textures {
            let mut views = TextureViews::EMPTY;
            let status = enc.batch_create_textures(
                core::slice::from_ref(&desc),
                core::slice::from_mut(&mut views),
            );
            assert_eq!(status, 0, "a small texture");
            for handle in views.owned_handles() {
                enc.pending_resource_retention.push_back(entry(
                    DestroyKind::Texture,
                    handle.raw(),
                    None,
                ));
            }
        }
        first
    })
}

/// Both drains of a level leave their batch to the thread, and all of it is freed.
///
/// Between the drains the encoder creates and destroys textures as a frame
/// does, which takes the same lock as the destroys on the thread.
#[test]
fn the_drains_of_a_released_level_go_to_the_thread() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    let mut samples = Vec::new();
    for (seq, counts) in (1..).zip(LEVEL) {
        samples.extend(retire_level(&mut enc, &device, counts, seq));
    }
    assert_eq!(samples.len(), 2);

    for seq in 1..=2 {
        counters[0].store(seq, Ordering::Release);
        enc.drain_retired_resource_retention();
        assert!(
            enc.destroyer.thread.is_some(),
            "the drain left the batch to the thread"
        );
        retire_level(&mut enc, &device, (0, 4), 0);
        let created = enc.pending_resource_retention.split_off(
            enc.pending_resource_retention
                .iter()
                .position(|entry| entry.seq == 0)
                .expect("the textures just queued"),
        );
        for entry in created {
            destroy_resources_bulk(entry.kind, &[entry.handle]);
        }
    }
    assert!(enc.pending_resource_retention.is_empty());

    enc.destroyer.finish();
    assert_eq!(enc.destroyer.waiting(), 0);
    assert_eq!(counters[1].load(Ordering::Acquire), 0, "every byte is back");
    for buffer in &samples {
        assert_eq!(buffer.retainCount(), 1, "only the test still holds it");
    }
    enc.shutdown_cleanup();
}

/// The staging wrappers of a loading frame go to the thread too, and their pages come back.
///
/// Every upload queues its level's wrapper behind the frame's submission, so
/// a frame that uploads much leaves the drain after it that many to destroy.
#[test]
fn the_staging_wrappers_of_a_loading_frame_go_to_the_thread() {
    const UPLOADS: usize = 1000;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    enc.current_submit_seq = 1;
    let staging: Vec<_> = (0..UPLOADS).map(|_| level_pages(0)).collect();
    for pages in &staging {
        drop(upload_level(&mut enc, 0x8701, (1, 0, None), pages, false));
    }
    retire_blit_reads(&mut enc, 1);
    assert_eq!(enc.pending_resource_retention.len(), UPLOADS);

    counters[0].store(1, Ordering::Release);
    enc.reclaim_retired_blit_retention();
    enc.drain_retired_resource_retention();
    assert!(enc.pending_resource_retention.is_empty());
    assert!(
        enc.destroyer.thread.is_some(),
        "the drain left the batch to the thread"
    );
    enc.destroyer.finish();
    assert!(
        staging.iter().all(|pages| Arc::strong_count(pages) == 1),
        "nothing holds the pages of a destroyed wrapper"
    );
    enc.shutdown_cleanup();
}

/// The padded copies of a chain's smallest levels go to the thread with their pages.
///
/// A compressed level whose rows are shorter than Metal's least row pitch is
/// copied into pages of the encoder's own, wrapped for that one upload. The
/// thread here takes nothing, so what the drain hands over stays waiting.
#[test]
fn the_padded_copies_of_a_loading_frame_go_to_the_thread() {
    const UPLOADS: usize = 200;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    enc.current_submit_seq = 1;
    enc.destroyer.thread = Some(thread::spawn(|| {}));
    for _ in 0..UPLOADS {
        upload_block(&mut enc, 0x8702, &Arc::new(PageBox::new_zeroed(8)));
    }
    retire_blit_reads(&mut enc, 1);
    let queued = enc.pending_resource_retention.len();
    assert_eq!(queued, 2 * UPLOADS, "a staging wrapper and a padded copy");
    let retained = counters[1].load(Ordering::Acquire);
    assert_ne!(retained, 0, "the padded copies count toward the total");

    counters[0].store(1, Ordering::Release);
    enc.drain_retired_resource_retention();
    assert_eq!(enc.destroyer.waiting(), queued, "all of it is the thread's");
    assert_eq!(
        counters[1].load(Ordering::Acquire),
        retained,
        "the bytes count until the pages go"
    );
    enc.destroyer.finish();
    assert_eq!(counters[1].load(Ordering::Acquire), 0, "every byte is back");
    enc.shutdown_cleanup();
}

/// `DrainRetiredNow`, a `Reset` and a shutdown return with the thread's batches gone.
///
/// Each is a point where the caller counts on the memory: the API thread
/// allocates under the cap, `Reset` replaces the implicit surfaces and
/// shutdown frees the counters.
#[test]
fn whoever_needs_the_memory_back_waits_for_the_thread() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    let mut returns_with_the_memory = |seq, name, wait: fn(&mut FrameEncoder)| {
        let sample = retire_level(&mut enc, &device, (9_877, 500), seq).expect("a buffer");
        counters[0].store(seq, Ordering::Release);
        enc.drain_retired_resource_retention();
        assert!(enc.destroyer.thread.is_some(), "{name}: handed over");
        wait(&mut enc);
        assert_eq!(enc.destroyer.waiting(), 0, "{name}");
        assert_eq!(counters[1].load(Ordering::Acquire), 0, "{name}");
        assert_eq!(sample.retainCount(), 1, "{name}");
    };
    returns_with_the_memory(1, "DrainRetiredNow", FrameEncoder::relieve_retention);
    returns_with_the_memory(2, "Reset", |enc| enc.reset_cleanup(&[]));
    returns_with_the_memory(3, "shutdown", FrameEncoder::shutdown_cleanup);
    assert!(enc.destroyer.thread.is_none(), "shutdown ended the thread");
}

/// A submission that waits for the GPU, and a wait for uploads, leave the thread's batches alone.
///
/// The batch is queued with no thread running, so it stays until someone
/// destroys it: the two waits return without it, and `DrainRetiredNow` takes
/// it.
#[test]
fn a_wait_for_the_gpu_does_not_wait_for_the_thread() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    let count = INLINE_HANDLES * 2;
    let batch = RetiredBatch {
        buffers: buffers(&device, count),
        ..RetiredBatch::default()
    };
    assert!(enc.destroyer.queue.offer(batch).is_ok());

    let sample = retire_level(&mut enc, &device, (INLINE_HANDLES, 0), 1).expect("a buffer");
    counters[0].store(1, Ordering::Release);
    enc.settle_waited_submission();
    assert_eq!(enc.destroyer.waiting(), count, "WaitForGpu left the batch");
    assert_eq!(sample.retainCount(), 1, "its own small drain is done");
    enc.retire_uploads_through(1);
    assert_eq!(enc.destroyer.waiting(), count, "RetireUploads left it too");
    enc.relieve_retention();
    assert_eq!(enc.destroyer.waiting(), 0, "DrainRetiredNow destroyed it");
    enc.shutdown_cleanup();
}

/// The wrapper the encoder queued for retention last.
fn last_queued_wrapper(enc: &FrameEncoder) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    let entry = enc.pending_resource_retention.back().expect("a wrapper");
    // SAFETY: the entry holds a live `MTLBuffer`, the wrapper just queued.
    unsafe { Retained::retain(entry.handle as *mut ProtocolObject<dyn MTLBuffer>) }
        .expect("a wrapper's handle")
}

/// A colour read-back's pages stay leased until the wrapper over them is destroyed.
///
/// The destination is released as soon as its copy is done, which the frame's
/// counter says long before a drain. The thread here takes nothing, so the
/// drain leaves the wrapper alive, and the lease with it.
#[test]
fn a_colour_read_backs_pages_stay_leased_until_its_wrapper_is_gone() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    enc.current_submit_seq = 1;
    enc.destroyer.thread = Some(thread::spawn(|| {}));

    let cells = CompletionPool::new();
    let mut cursor = CompletionDrain::default();
    let mut lease = GuestPageLease::for_owner_pooled(Arc::new(PageBox::new_zeroed(4096)), &cells);
    let lease_descriptor = lease.descriptor();
    let mut lease_ended = || {
        cells.drain(&mut cursor, 16, |_| {});
        lease.maintain()
    };
    // SAFETY: the test keeps the lease past the drain that drops this owner.
    let pages = unsafe { lease_descriptor.adopt_owner() }.expect("the destination");
    assert!(enc.queue_color_readback(ColorReadback {
        // The test frame's back buffer, which nothing submits.
        color_handle: 0x1000,
        texture_id: TextureId::from_raw(0),
        level: 0,
        slice: 0,
        width: 32,
        height: 32,
        bytes_per_row: 128,
        logical_size: (32, 32),
        pages,
        outcome: 0,
    }));
    let wrapper = last_queued_wrapper(&enc);
    let sample = retire_level(&mut enc, &device, (INLINE_HANDLES + 1, 0), 1).expect("a buffer");

    counters[0].store(1, Ordering::Release);
    assert!(!lease_ended(), "the copy is done and nothing drained");
    enc.settle_waited_submission();
    assert_eq!(wrapper.retainCount(), 2, "the wrapper waits for the thread");
    assert!(!lease_ended(), "and so do its pages");

    enc.destroyer.finish();
    assert_eq!(wrapper.retainCount(), 1, "the wrapper is gone");
    assert_eq!(sample.retainCount(), 1);
    assert!(lease_ended(), "and the PE side has its pages back");
    enc.shutdown_cleanup();
}

/// An index read-back's wrapper is gone when the wait for its copy returns, however big the drain.
///
/// The pages under it belong to the caller, who may free them from then on.
/// The thread here takes nothing, so what the drain hands over stays waiting
/// and a wrapper among it would still be alive.
#[test]
fn a_read_back_wrapper_ends_before_the_wait_returns() {
    const LEN: u32 = 4096;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    reset_test_frame(&mut enc);
    enc.current_submit_seq = 1;
    enc.destroyer.thread = Some(thread::spawn(|| {}));

    let mut indices = PageBox::new_zeroed(LEN as usize);
    let index_buffer = BufferId::from_raw(0x9101);
    let source = buffers(&device, 1)[0];
    enc.buffer_cache.insert(index_buffer, staged(source, 0));
    assert!(enc.readback_device_buffer(
        index_buffer,
        indices.as_mut_ptr() as u64,
        indices.len() as u64
    ));
    let index_wrapper = last_queued_wrapper(&enc);

    let count = INLINE_HANDLES + 1;
    let sample = retire_level(&mut enc, &device, (count, 0), 1).expect("a buffer");
    counters[0].store(1, Ordering::Release);
    enc.settle_waited_submission();
    assert_eq!(index_wrapper.retainCount(), 1, "the index read-back's");
    assert_eq!(enc.destroyer.waiting(), count, "the rest is the thread's");
    assert_eq!(sample.retainCount(), 2, "and still alive");

    enc.destroyer.finish();
    assert_eq!(sample.retainCount(), 1);
    enc.shutdown_cleanup();
}

/// The wrapper over a backing renamed under an open `Lock` is gone after its drain, however large.
///
/// The PE side keeps the replaced pages until the last `Unlock`, so they come
/// in a later and smaller drain, which frees them at once. The thread here
/// takes nothing: a wrapper left to it would still be alive then.
#[test]
fn a_wrapper_renamed_under_an_open_lock_ends_in_its_own_drain() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    enc.current_submit_seq = 1;
    enc.destroyer.thread = Some(thread::spawn(|| {}));

    let buffer = BufferId::from_raw(0x9201);
    let (replaced, fresh) = (PageBox::new_zeroed(1), PageBox::new_zeroed(1));
    let mut draw_from = |pages: &PageBox| {
        let (handle, _) = enc.ensure_vbib_mtl_buffer(
            buffer,
            pages.as_ptr() as u64,
            pages.len() as u64,
            pages.generation(),
        );
        assert_ne!(handle, 0, "a wrapper over the backing");
        handle
    };
    let stale = draw_from(&replaced);
    // SAFETY: the encoder's cache holds the wrapper it just made.
    let stale = unsafe { Retained::retain(stale as *mut ProtocolObject<dyn MTLBuffer>) }
        .expect("a wrapper's handle");
    draw_from(&fresh);

    let count = INLINE_HANDLES + 1;
    let sample = retire_level(&mut enc, &device, (count, 0), 1).expect("a buffer");
    counters[0].store(1, Ordering::Release);
    enc.drain_retired_resource_retention();
    assert_eq!(stale.retainCount(), 1, "only the test still holds it");
    assert_eq!(enc.destroyer.waiting(), count, "the rest is the thread's");
    assert_eq!(sample.retainCount(), 2, "and still alive");

    drop(stale);
    enc.shutdown_cleanup();
}

/// A drain that takes a renamed buffer's wrapper and its pages destroys the wrapper first.
///
/// They come in two entries, the ordinary rename in the middle of a frame.
/// Metal calls the wrapper's deallocator when the wrapper goes, which looks
/// at the lease of the pages then.
#[test]
fn a_drain_destroys_a_renamed_wrapper_before_its_pages_go() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("MTLCreateSystemDefaultDevice returned nil, skipping");
        return;
    };
    let counters = [AtomicU64::new(0), AtomicU64::new(0)];
    let (mut enc, _record) = encoder_with_record(&device, &counters);
    enc.current_submit_seq = 1;

    let mut replaced = PageBox::new_zeroed(1);
    let (address, length) = (replaced.as_mut_ptr(), replaced.len());
    let generation = replaced.generation();
    let cells = Rc::new(CompletionPool::new());
    let lease = Rc::new(GuestOwnedPageLease::new(replaced, &cells, None));
    // SAFETY: the test keeps the lease past the drain that drops this owner.
    let pages = unsafe { lease.descriptor().adopt() }.expect("the retired backing");
    let pages_went_first = Rc::new(Cell::new(None));
    let deallocator = {
        let (cells, lease) = (Rc::clone(&cells), Rc::clone(&lease));
        let pages_went_first = Rc::clone(&pages_went_first);
        RcBlock::new(move |_: NonNull<core::ffi::c_void>, _: usize| {
            cells.drain(&mut CompletionDrain::default(), 16, |_| {});
            pages_went_first.set(Some(lease.completed()));
        })
    };
    // SAFETY: the lease keeps the pages alive past the wrapper.
    let wrapper = unsafe {
        device.newBufferWithBytesNoCopy_length_options_deallocator(
            NonNull::new(address.cast()).expect("the backing's address"),
            length,
            MTLResourceOptions::StorageModeShared,
            Some(&deallocator),
        )
    }
    .expect("a wrapper over the backing");
    let wrapper = Retained::into_raw(wrapper).cast::<core::ffi::c_void>() as u64;

    let buffer = BufferId::from_raw(0x9301);
    enc.buffer_cache.insert(
        buffer,
        BufferGpuState {
            // SAFETY: the handle carries the wrapper's only retain.
            mtl_buffer: unsafe { MetalHandle::new(wrapper) },
            device_buffer: MetalHandle::NULL,
            is_staged: false,
            backing_ptr: address as u64,
            length: length as u64,
            backing_generation: generation,
            last_submit_seq: 1,
        },
    );
    let fresh = PageBox::new_zeroed(1);
    let (handle, _) = enc.ensure_vbib_mtl_buffer(
        buffer,
        fresh.as_ptr() as u64,
        fresh.len() as u64,
        fresh.generation(),
    );
    assert_ne!(handle, 0, "a wrapper over the fresh backing");
    enc.intake_vbib_retention(NativeVbibRetention {
        buffer_id: buffer,
        page_box: pages,
        last_submit_seq: 1,
    });
    assert_eq!(enc.pending_resource_retention.len(), 2);

    counters[0].store(1, Ordering::Release);
    enc.drain_retired_resource_retention();
    assert_eq!(
        pages_went_first.get(),
        Some(false),
        "the wrapper went first"
    );
    cells.drain(&mut CompletionDrain::default(), 16, |_| {});
    assert!(lease.completed(), "and the pages in the same drain");
    enc.shutdown_cleanup();
}
