//! The open of shared storage, over the port its creator made.
//!
//! The tests hand `open_port` a send right to the port `createMachPort`
//! returns and register no name, since the bootstrap server keeps a
//! registration, and the storage behind it, after the process that made it
//! exits. The name path is covered here where it parses a name and where it
//! refuses: an unknown or unterminated name, or a broker nothing registered.
//! A look-up that finds a registered name is covered by the end-to-end tests,
//! where the creating runtime registers the texture, and a broker's answer by
//! the tests of `mach`, against a broker of their own.

use std::{
    sync::{Arc, atomic::AtomicBool},
    thread,
    time::Duration,
};

use mtld3d_core::format::map_d3d_format;
use mtld3d_shared::{
    DeviceRecordHandle, SHARED_TEXTURE_NAME_LEN,
    mtl::{PixelFormat, PresentDebugFlags, Swizzle},
};
use mtld3d_types::{D3DFMT_A8B8G8R8, D3DFMT_A8R8G8B8, D3DFMT_R8G8B8, D3DFMT_X8R8G8B8};
use objc2::{
    rc::{Weak, autoreleasepool},
    runtime::NSObjectProtocol,
};
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCreateSystemDefaultDevice, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLRenderPassDescriptor, MTLResourceOptions, MTLSharedEvent, MTLSize, MTLStoreAction,
    MTLTextureDescriptor, MTLTextureSwizzle, MTLTextureSwizzleChannels,
};

use super::*;

/// Width of the shared textures, whose 256-byte rows no linear texture finds too narrow.
const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;

/// `MACH_PORT_RIGHT_SEND` of `<mach/port.h>`.
const MACH_PORT_RIGHT_SEND: libc::c_uint = 0;

/// A broker-form name whose broker no test registers.
const V2_VALID: &[u8; V2_NAME_LEN] = b"DXMT_shared_v2_00000000d3d9e7e5_fedcba9876543210";

unsafe extern "C" {
    /// Add `delta` user references to one right of the port `name`.
    fn mach_port_mod_refs(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right: libc::c_uint,
        delta: libc::c_int,
    ) -> libc::kern_return_t;
    /// The user references this task holds of one right of the port `name`.
    fn mach_port_get_refs(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
        right: libc::c_uint,
        refs: *mut libc::c_uint,
    ) -> libc::kern_return_t;
}

/// What `publish` made: the texture and the send right to its port that its creator holds.
struct Published {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    port: SendRight,
}

/// A queue on the system device and a record around it, as `create_command_queue` builds one.
fn test_record() -> (Retained<ProtocolObject<dyn MTLDevice>>, Arc<DeviceRecord>) {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    let queue = device.newCommandQueue().expect("a command queue");
    // SAFETY: `Retained::into_raw` hands the queue's retain to the handle,
    // which the record's `Drop` releases.
    let handle = unsafe { MetalHandle::new(Retained::into_raw(queue) as u64) };
    (
        device,
        DeviceRecord::new(handle, None, PresentDebugFlags::empty()).expect("a presenter kqueue"),
    )
}

/// Play the creating runtime's part: make a shared texture and the port that names it.
///
/// The Metal calls the Direct3D 11 runtime of the process makes for a shared
/// texture, which this layer only opens, short of registering the port. The
/// storage is `Private`, the one mode Metal shares:
/// `newSharedTextureWithDescriptor:` answers nil for `Shared` and `Managed`,
/// so no test can publish storage the open refuses for its mode.
fn publish(device: &ProtocolObject<dyn MTLDevice>, usage: MTLTextureUsage) -> Published {
    assert!(
        MachPortTextureHandle::class().responds_to(Sel::register(c"initWithMachPort:")),
        "this macOS's MTLSharedTextureHandle has no initWithMachPort:, so no shared texture opens"
    );
    // SAFETY: objc2 typed binding; class-method constructor returning a fresh
    // autoreleased descriptor.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::BGRA8Unorm,
            usize::try_from(WIDTH).expect("u32 fits usize"),
            usize::try_from(HEIGHT).expect("u32 fits usize"),
            false,
        )
    };
    desc.setUsage(usage);
    desc.setStorageMode(MTLStorageMode::Private);
    let texture = device
        .newSharedTextureWithDescriptor(&desc)
        .expect("a shared texture");
    let handle = texture
        .newSharedTextureHandle()
        .expect("a shared texture handle")
        .downcast::<MachPortTextureHandle>()
        .expect("an MTLSharedTextureHandle");
    assert!(
        handle.respondsToSelector(Sel::register(c"createMachPort")),
        "this macOS's MTLSharedTextureHandle has no createMachPort"
    );
    // SAFETY: the handle answers the selector, asserted above.
    let port = unsafe { handle.create_mach_port() };
    // SAFETY: `createMachPort` hands the caller one user reference of the
    // send right it returns.
    let port = unsafe { SendRight::adopt(port) }.expect("createMachPort made a port");
    Published { texture, port }
}

/// A shared texture of the usage the encoder gives a render-target texture.
fn publish_render_target(device: &ProtocolObject<dyn MTLDevice>) -> Published {
    publish(
        device,
        MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget,
    )
}

/// One more user reference of `port`, as a look-up of its registered name hands back.
fn look_up_reference(port: &SendRight) -> SendRight {
    // SAFETY: a Mach call on this task; `port` is a live send right of it.
    let status =
        unsafe { mach_port_mod_refs(mach::task_self(), port.name(), MACH_PORT_RIGHT_SEND, 1) };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_mod_refs");
    // SAFETY: the call above added the user reference the right takes over.
    unsafe { SendRight::adopt(port.name()) }.expect("a live port is not MACH_PORT_NULL")
}

/// Open `params` over a look-up's reference of `published`'s port, as `open_shared_texture` does.
fn open(record: &DeviceRecord, params: &OpenSharedTextureParams, published: &Published) -> bool {
    open_port(
        record,
        params,
        look_up_reference(&published.port),
        c"the published port",
    )
}

/// The open of a `width` by `HEIGHT` `A8R8G8B8` texture of `usage`, with an empty name.
fn request(tex_id: u64, width: u32, usage: TextureUsage) -> OpenSharedTextureParams {
    OpenSharedTextureParams {
        record_handle: DeviceRecordHandle::NULL,
        tex_id,
        width,
        height: HEIGHT,
        d3d_format: D3DFMT_A8R8G8B8,
        pixel_format: PixelFormat::Bgra8Unorm,
        usage,
        pad0: 0,
        name: [0; SHARED_TEXTURE_NAME_LEN],
        pad1: [0; 2],
    }
}

/// The texture `record`'s table holds under `tex_id`, with a retain of the caller's.
fn filed(record: &DeviceRecord, tex_id: u64) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    record
        .shared_textures()
        .lock()
        .get(&tex_id)
        .and_then(|entry| entry.texture.into_retained())
}

/// The user references this task holds of the send right `name`.
fn send_refs(name: libc::mach_port_t) -> u32 {
    let mut refs = 0;
    // SAFETY: a Mach call on this task, `refs` a live out slot.
    let status =
        unsafe { mach_port_get_refs(mach::task_self(), name, MACH_PORT_RIGHT_SEND, &raw mut refs) };
    assert_eq!(status, libc::KERN_SUCCESS, "mach_port_get_refs");
    refs
}

/// Clear `texture` to `value` in all four channels on `queue`, wait for the GPU and check it ran.
fn clear(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    texture: &ProtocolObject<dyn MTLTexture>,
    value: u8,
) {
    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    // SAFETY: index 0 of a fresh descriptor's colour attachments.
    let color0 = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    color0.setTexture(Some(texture));
    color0.setLoadAction(MTLLoadAction::Clear);
    color0.setStoreAction(MTLStoreAction::Store);
    let level = f64::from(value) / 255.0;
    color0.setClearColor(MTLClearColor {
        red: level,
        green: level,
        blue: level,
        alpha: level,
    });
    let cmd = queue.commandBuffer().expect("a command buffer");
    let encoder = cmd
        .renderCommandEncoderWithDescriptor(&pass)
        .expect("a render encoder");
    encoder.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(
        cmd.status(),
        MTLCommandBufferStatus::Completed,
        "the clear: {:?}",
        cmd.error()
    );
}

/// Read the first texel of `texture` on `queue`, checking that the copy ran.
fn first_texel(
    device: &ProtocolObject<dyn MTLDevice>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    texture: &ProtocolObject<dyn MTLTexture>,
) -> [u8; 4] {
    let width = usize::try_from(WIDTH).expect("u32 fits usize");
    let height = usize::try_from(HEIGHT).expect("u32 fits usize");
    let row = width * 4;
    let buffer = device
        .newBufferWithLength_options(row * height, MTLResourceOptions::StorageModeShared)
        .expect("a readback buffer");
    let cmd = queue.commandBuffer().expect("a command buffer");
    let blit = cmd.blitCommandEncoder().expect("a blit encoder");
    // SAFETY: the copy covers exactly the texture's one level and the buffer
    // holds `row * height` bytes.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            texture,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width, height, depth: 1 },
            &buffer,
            0,
            row,
            row * height,
        );
    }
    blit.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(
        cmd.status(),
        MTLCommandBufferStatus::Completed,
        "the read-back: {:?}",
        cmd.error()
    );
    let mut texel = [0u8; 4];
    // SAFETY: a shared-storage buffer of at least four bytes, read after the
    // command buffer that fills it completed.
    unsafe {
        core::ptr::copy_nonoverlapping(
            buffer.contents().as_ptr().cast::<u8>(),
            texel.as_mut_ptr(),
            4,
        );
    }
    texel
}

/// A view of every level and the one slice of `texture`, `None` when Metal declines it.
fn view(
    texture: &ProtocolObject<dyn MTLTexture>,
    format: PixelFormat,
    swizzle: MTLTextureSwizzleChannels,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    // SAFETY: objc2 typed binding; `texture` is live, and the ranges cover
    // exactly its levels and its one slice.
    unsafe {
        texture.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
            mtl_pixel_format(format),
            texture.textureType(),
            NSRange::new(0, texture.mipmapLevelCount()),
            NSRange::new(0, 1),
            swizzle,
        )
    }
}

/// A texture another runtime published opens over its port as the same storage.
///
/// `publish` runs the Metal calls of the creating runtime, `open_port` what a
/// D3D9 open of its handle runs after the look-up, and what one queue clears
/// through either texture the other queue reads through the other.
#[test]
fn a_published_texture_opens_over_its_port_as_the_same_storage() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);

    assert!(open(
        &record,
        &request(0x7001, WIDTH, TextureUsage::RENDER_TARGET),
        &published
    ));
    let opened = filed(&record, 0x7001).expect("the open files the texture");
    assert_eq!(record.shared_textures().live.load(Ordering::Relaxed), 1);
    assert_eq!(
        (opened.width(), opened.height()),
        (
            usize::try_from(WIDTH).expect("u32 fits usize"),
            usize::try_from(HEIGHT).expect("u32 fits usize")
        )
    );
    assert_eq!(opened.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
    assert_eq!(opened.storageMode(), MTLStorageMode::Private);

    // Two queues, as two runtimes have.
    let producer = device.newCommandQueue().expect("a queue");
    let consumer = device.newCommandQueue().expect("a queue");
    clear(&producer, &published.texture, 0x40);
    assert_eq!(first_texel(&device, &consumer, &opened), [0x40; 4]);
    clear(&producer, &opened, 0xc0);
    assert_eq!(
        first_texel(&device, &consumer, &published.texture),
        [0xc0; 4]
    );
}

#[test]
fn an_open_refuses_another_extent() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);

    assert!(!open(
        &record,
        &request(0x7101, WIDTH * 2, TextureUsage::empty()),
        &published
    ));
    assert!(
        record.shared_textures().lock().is_empty(),
        "a refused open files nothing"
    );
    assert_eq!(record.shared_textures().live.load(Ordering::Relaxed), 0);
    assert!(
        open(
            &record,
            &request(0x7102, WIDTH, TextureUsage::empty()),
            &published
        ),
        "the published port opens at its own extent"
    );
}

#[test]
fn an_open_refuses_an_unknown_or_unterminated_name() {
    let (_device, record) = test_record();

    let mut unknown = request(0x7103, WIDTH, TextureUsage::empty());
    unknown.name[..20].copy_from_slice(b"mtld3d-test-missing-");
    assert!(!open_shared_texture(&record, &unknown));

    let mut unterminated = request(0x7104, WIDTH, TextureUsage::empty());
    unterminated.name = [b'x'; SHARED_TEXTURE_NAME_LEN];
    assert!(!open_shared_texture(&record, &unterminated));

    let mut unregistered_broker = request(0x7105, WIDTH, TextureUsage::empty());
    unregistered_broker.name[..V2_NAME_LEN].copy_from_slice(V2_VALID);
    assert!(!open_shared_texture(&record, &unregistered_broker));

    assert!(
        record.shared_textures().lock().is_empty(),
        "a refused open files nothing"
    );
    assert_eq!(record.shared_textures().live.load(Ordering::Relaxed), 0);
}

#[test]
fn an_open_refuses_another_pixel_format() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);
    let mut params = request(0x7201, WIDTH, TextureUsage::empty());
    params.d3d_format = D3DFMT_A8B8G8R8;
    params.pixel_format = PixelFormat::Rgba8Unorm;

    assert!(!open(&record, &params, &published));
    assert!(filed(&record, 0x7201).is_none());
    assert!(
        open(
            &record,
            &request(0x7202, WIDTH, TextureUsage::empty()),
            &published
        ),
        "the published port opens in its own format"
    );
}

/// Storage the creating runtime made for sampling alone opens for sampling, never as a target.
///
/// A render target asked for by the D3D9 usage, and the one the upload pass
/// needs for a format whose uploads it widens (`R8G8B8` onto `BGRA8Unorm`),
/// are both refused over it.
#[test]
fn an_open_refuses_a_render_target_over_storage_without_render_target_usage() {
    let (device, record) = test_record();
    let published = publish(&device, MTLTextureUsage::ShaderRead);

    assert!(!open(
        &record,
        &request(0x7301, WIDTH, TextureUsage::RENDER_TARGET),
        &published
    ));

    let mut widened = request(0x7302, WIDTH, TextureUsage::empty());
    widened.d3d_format = D3DFMT_R8G8B8;
    assert!(!open(&record, &widened, &published));

    assert!(open(
        &record,
        &request(0x7303, WIDTH, TextureUsage::empty()),
        &published
    ));
    assert!(filed(&record, 0x7301).is_none());
    assert!(filed(&record, 0x7302).is_none());
    assert!(filed(&record, 0x7303).is_some());
}

/// An opened texture takes the views the encoder makes of a colour texture of its format.
///
/// The sRGB twin of `A8R8G8B8`, and for `X8R8G8B8` the alpha-one swizzle
/// over the texture and over its sRGB twin, as a render target gets them, and
/// the swizzled sRGB twin a sampled texture gets.
#[test]
fn an_opened_texture_takes_the_swizzled_and_srgb_views() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);
    assert!(open(
        &record,
        &request(0x7401, WIDTH, TextureUsage::RENDER_TARGET),
        &published
    ));
    let opened = filed(&record, 0x7401).expect("the open files the texture");

    let argb = map_d3d_format(D3DFMT_A8R8G8B8).expect("A8R8G8B8 maps");
    let xrgb = map_d3d_format(D3DFMT_X8R8G8B8).expect("X8R8G8B8 maps");
    assert_eq!(argb.metal_pixel_format(), PixelFormat::Bgra8Unorm);
    assert_eq!(argb.swizzle(), None);
    assert_eq!(xrgb.metal_pixel_format(), PixelFormat::Bgra8Unorm);
    assert_eq!(
        xrgb.swizzle(),
        Some([Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::One])
    );
    let identity = MTLTextureSwizzleChannels {
        red: MTLTextureSwizzle::Red,
        green: MTLTextureSwizzle::Green,
        blue: MTLTextureSwizzle::Blue,
        alpha: MTLTextureSwizzle::Alpha,
    };
    let alpha_one = MTLTextureSwizzleChannels {
        alpha: MTLTextureSwizzle::One,
        ..identity
    };
    let srgb = PixelFormat::Bgra8Unorm
        .srgb_twin()
        .expect("BGRA8Unorm has an sRGB twin");

    let srgb_twin = view(&opened, srgb, identity).expect("the sRGB twin");
    assert!(view(&opened, PixelFormat::Bgra8Unorm, alpha_one).is_some());
    assert!(view(&srgb_twin, srgb, alpha_one).is_some());
    assert!(view(&opened, srgb, alpha_one).is_some());
}

/// The table holds one retain per entry and gives it back when it drops or replaces it.
#[test]
fn a_table_that_drops_releases_its_storage() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);
    let params = request(0x7501, WIDTH, TextureUsage::RENDER_TARGET);
    assert!(open(&record, &params, &published));
    let first = filed(&record, 0x7501).expect("the open files the texture");
    let filed_count = first.retainCount();

    assert!(open(&record, &params, &published));
    assert_eq!(
        first.retainCount(),
        filed_count - 1,
        "a second open under one id releases the first storage"
    );
    assert_eq!(record.shared_textures().live.load(Ordering::Relaxed), 1);

    let second = filed(&record, 0x7501).expect("the second open files the texture");
    let held = second.retainCount();
    drop(record);
    assert_eq!(
        second.retainCount(),
        held - 1,
        "the record's table releases its retain when it drops"
    );
}

/// Each `storage` call hands out a retain of its own, and `release` gives the entry's back once.
///
/// The table keeps its retain across any number of `storage` calls, so a
/// create that fails after one, or a second create of the id, finds the
/// storage again. `release` of another id leaves the entry alone, and a second
/// `release` of the same id finds nothing and changes nothing.
#[test]
fn storage_lends_a_retain_and_release_gives_the_entry_back_once() {
    let (device, _record) = test_record();
    let table = SharedTextures::new();
    let texture = publish_render_target(&device).texture;
    let base = texture.retainCount();

    table.insert(0x7601, Retained::clone(&texture));
    assert_eq!(table.live.load(Ordering::Relaxed), 1);
    assert_eq!(texture.retainCount(), base + 1, "the entry owns one retain");

    let first = table.storage(0x7601).expect("the filed storage");
    let second = table.storage(0x7601).expect("the storage again");
    assert!(core::ptr::eq(
        Retained::as_ptr(&first),
        Retained::as_ptr(&texture)
    ));
    assert_eq!(
        texture.retainCount(),
        base + 3,
        "each lend is a retain of its own"
    );
    drop((first, second));
    assert_eq!(
        texture.retainCount(),
        base + 1,
        "the entry keeps its retain across lends"
    );
    assert!(table.storage(0x7602).is_none(), "no entry, no storage");

    table.release(0x7602);
    assert_eq!(
        table.live.load(Ordering::Relaxed),
        1,
        "another id is not released"
    );
    assert_eq!(texture.retainCount(), base + 1);

    table.release(0x7601);
    assert_eq!(table.live.load(Ordering::Relaxed), 0);
    assert!(table.storage(0x7601).is_none());
    assert_eq!(
        texture.retainCount(),
        base,
        "the entry's retain is released"
    );

    table.release(0x7601);
    assert_eq!(
        table.live.load(Ordering::Relaxed),
        0,
        "a second release finds nothing"
    );
    assert_eq!(texture.retainCount(), base);
}

/// The live count follows inserts, replacements and releases, so it reads zero only when empty.
#[test]
fn the_live_count_equals_the_number_of_entries() {
    let (device, _record) = test_record();
    let table = SharedTextures::new();
    let texture = publish_render_target(&device).texture;
    let entries = |table: &SharedTextures| {
        let live = table.live.load(Ordering::Relaxed);
        assert_eq!(
            usize::try_from(live).expect("u32 fits usize"),
            table.lock().len()
        );
        live
    };

    assert_eq!(entries(&table), 0);
    table.insert(0x7701, Retained::clone(&texture));
    table.insert(0x7702, Retained::clone(&texture));
    assert_eq!(entries(&table), 2);
    table.insert(0x7702, Retained::clone(&texture));
    assert_eq!(entries(&table), 2, "a replacement adds no entry");
    table.release(0x7701);
    assert_eq!(entries(&table), 1);
    table.release(0x7702);
    assert_eq!(entries(&table), 0);
}

/// The open gives back every user reference of the looked-up send right it took.
///
/// The port the creating runtime made has one name in this task, and a
/// look-up of its registered name returns that name with one more user
/// reference, which `look_up_reference` adds the same way. Once the open
/// returns, with the opened texture still in the table, the count is where it
/// was. So neither the handle nor the texture takes the look-up's reference
/// over, and the open deallocates it. Dropping the record deallocates the
/// opened texture, which a weak reference shows, and the count is still where
/// it was after that.
#[test]
fn an_open_leaves_the_ports_user_references_as_it_found_them() {
    let (device, record) = test_record();
    let published = publish_render_target(&device);
    let port = published.port.name();

    let before = send_refs(port);
    let looked_up = look_up_reference(&published.port);
    assert_eq!(looked_up.name(), port, "one port has one name in a task");
    let while_looked_up = send_refs(port);
    drop(looked_up);
    assert_eq!(while_looked_up, before + 1);
    assert_eq!(send_refs(port), before);

    let opened = autoreleasepool(|_| {
        assert!(open(
            &record,
            &request(0x7801, WIDTH, TextureUsage::RENDER_TARGET),
            &published
        ));
        Weak::from_retained(&filed(&record, 0x7801).expect("the open files the texture"))
    });
    let after_open = send_refs(port);
    drop(record);
    assert!(
        opened.load().is_none(),
        "dropping the record deallocates the opened texture"
    );
    let after_drop = send_refs(port);
    eprintln!(
        "send right {port:#x}: {before} user references before the open, {while_looked_up} \
         while a look-up holds one, {after_open} after the open, {after_drop} once the table \
         dropped"
    );
    assert_eq!(after_open, before);
    assert_eq!(after_drop, before);
}

/// The create of a `WIDTH` by `HEIGHT` `A8R8G8B8` shared texture under `tex_id`.
fn create_request(tex_id: u64) -> CreateSharedTextureParams {
    CreateSharedTextureParams {
        record_handle: DeviceRecordHandle::NULL,
        tex_id,
        width: WIDTH,
        height: HEIGHT,
        pixel_format: PixelFormat::Bgra8Unorm,
        pad0: 0,
        name: [0; SHARED_TEXTURE_NAME_LEN],
        pad1: [0; 2],
    }
}

/// The queue of `record`, on which its creation-time clears run.
fn record_queue(record: &DeviceRecord) -> Retained<ProtocolObject<dyn MTLCommandQueue>> {
    record.queue().into_retained().expect("the record's queue")
}

/// A created texture is the storage a texture of the create's shape needs, cleared.
#[test]
fn a_created_texture_is_a_cleared_private_render_target_of_the_create() {
    let (device, record) = test_record();
    let name = create_shared_texture(&record, &create_request(0x7901)).expect("a created texture");
    let created = filed(&record, 0x7901).expect("the create files the texture");
    assert_eq!(
        (created.width(), created.height()),
        (
            usize::try_from(WIDTH).expect("u32 fits usize"),
            usize::try_from(HEIGHT).expect("u32 fits usize")
        )
    );
    assert_eq!(created.textureType(), MTLTextureType::Type2D);
    assert_eq!(created.mipmapLevelCount(), 1);
    assert_eq!(created.sampleCount(), 1);
    assert_eq!(created.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
    assert_eq!(created.storageMode(), MTLStorageMode::Private);
    assert!(
        created
            .usage()
            .contains(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget)
    );
    assert_eq!(
        first_texel(&device, &record_queue(&record), &created),
        [0; 4]
    );
    let name = CStr::from_bytes_until_nul(&name).expect("a terminated name");
    assert!(
        broker_name(name).is_some(),
        "{name:?} is a broker-form name"
    );
}

/// A create returns only once its texture's clear has run, so no other queue reads it first.
///
/// The record's queue is held behind an event that a thread signals after a
/// delay, and the clear queues behind it: a create that only committed its
/// clear would return before the signal.
#[test]
fn a_create_returns_only_once_its_clear_has_run() {
    let (_, record) = test_record();
    let queue = record_queue(&record);
    let event = queue.device().newSharedEvent().expect("a shared event");
    let gate = queue.commandBuffer().expect("a command buffer");
    gate.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
    gate.commit();
    let signaled = Arc::new(AtomicBool::new(false));
    let releaser = {
        let signaled = Arc::clone(&signaled);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            signaled.store(true, Ordering::Release);
            event.setSignaledValue(1);
        })
    };
    create_shared_texture(&record, &create_request(0x7c01)).expect("a created texture");
    assert!(
        signaled.load(Ordering::Acquire),
        "the create returned before the queue could run its clear"
    );
    releaser.join().expect("the thread that releases the queue");
}

/// A created texture opens through the name its create returned, as the same storage.
///
/// The open resolves the name through the process's broker, as a runtime of
/// another process does, and what one queue clears through one texture the
/// other reads through the other.
#[test]
fn a_created_texture_opens_through_its_name_as_the_same_storage() {
    let (device, record) = test_record();
    let name = create_shared_texture(&record, &create_request(0x7a01)).expect("a created texture");
    let created = filed(&record, 0x7a01).expect("the create files the texture");

    let (_, other_device) = test_record();
    let mut params = request(0x7a02, WIDTH, TextureUsage::RENDER_TARGET);
    params.name = name;
    assert!(open_shared_texture(&other_device, &params));
    let opened = filed(&other_device, 0x7a02).expect("the open files the texture");

    let producer = device.newCommandQueue().expect("a queue");
    let consumer = device.newCommandQueue().expect("a queue");
    clear(&producer, &created, 0x50);
    assert_eq!(first_texel(&device, &consumer, &opened), [0x50; 4]);
}

/// Releasing a created texture's entry revokes its name, so a later open finds nothing.
#[test]
fn releasing_a_created_texture_revokes_its_name() {
    let (_, record) = test_record();
    let name = create_shared_texture(&record, &create_request(0x7b01)).expect("a created texture");
    record.shared_textures().release(0x7b01);
    assert!(filed(&record, 0x7b01).is_none());

    let (_, other_device) = test_record();
    let mut params = request(0x7b02, WIDTH, TextureUsage::RENDER_TARGET);
    params.name = name;
    assert!(!open_shared_texture(&other_device, &params));
    assert!(filed(&other_device, 0x7b02).is_none());
}

/// A revoke ends a created texture's name at once and leaves the entry's storage filed.
///
/// The entry's later release finds the publication gone and revokes nothing a
/// second time; an opened texture, which publishes nothing, revokes nothing.
#[test]
fn a_revoke_ends_a_created_textures_name_and_keeps_its_storage() {
    let (_, record) = test_record();
    let name = create_shared_texture(&record, &create_request(0x7d01)).expect("a created texture");
    let (_, other_device) = test_record();
    let mut params = request(0x7d04, WIDTH, TextureUsage::RENDER_TARGET);
    params.name = name;
    assert!(open_shared_texture(&other_device, &params));
    assert!(
        !other_device.shared_textures().revoke(0x7d04),
        "an opened texture publishes nothing to revoke"
    );

    assert!(record.shared_textures().revoke(0x7d01));
    assert!(filed(&record, 0x7d01).is_some(), "the storage stays filed");
    params.tex_id = 0x7d02;
    assert!(!open_shared_texture(&other_device, &params));
    assert!(filed(&other_device, 0x7d02).is_none());

    assert!(
        !record.shared_textures().revoke(0x7d01),
        "a second revoke finds nothing"
    );
    assert!(
        !record.shared_textures().revoke(0x7d03),
        "an id the table does not hold"
    );
    record.shared_textures().release(0x7d01);
    assert!(filed(&record, 0x7d01).is_none());
}

/// `V2_VALID` with the byte at `at` replaced by `byte`.
fn v2_with(at: usize, byte: u8) -> CString {
    let mut name = *V2_VALID;
    name[at] = byte;
    CString::new(name).expect("no test byte is NUL")
}

/// A broker-form name splits into its broker's service name and the id it asks for.
#[test]
fn a_broker_form_name_names_its_broker_and_id() {
    let name = CString::new(*V2_VALID).expect("no NUL");
    assert_eq!(
        broker_name(&name),
        Some((
            c"DXMT_shared_v2_00000000d3d9e7e5".to_owned(),
            0xfedc_ba98_7654_3210
        ))
    );
    assert_eq!(
        broker_name(c"DXMT_shared_v2_ffffffffffffffff_0000000000000001"),
        Some((c"DXMT_shared_v2_ffffffffffffffff".to_owned(), 1))
    );
}

/// A name that is not exactly the broker form is looked up as a registration of its own.
///
/// Each byte class of the form is broken once: the prefix, a digit of the
/// broker and of the id (not hex, uppercase hex, not ASCII), and the
/// separator, and the length is one short and one long.
#[test]
fn any_other_name_is_not_the_broker_form() {
    assert_eq!(
        broker_name(c"DXMT_shared_resource_0123456789abcdef0123456789abcdef"),
        None,
        "the form a registration of its own has"
    );
    assert_eq!(broker_name(c""), None);
    for (at, byte) in [
        (0, b'E'),
        (14, b'-'),
        (15, b'g'),
        (22, b'A'),
        (30, 0xff),
        (31, b'-'),
        (32, b'g'),
        (40, b'F'),
        (47, 0xff),
    ] {
        assert_eq!(
            broker_name(&v2_with(at, byte)),
            None,
            "byte {at} replaced by {byte:#x}"
        );
    }
    let short = CString::new(&V2_VALID[..V2_NAME_LEN - 1]).expect("no NUL");
    assert_eq!(broker_name(&short), None, "47 bytes");
    let mut long = V2_VALID.to_vec();
    long.push(b'0');
    let long = CString::new(long).expect("no NUL");
    assert_eq!(broker_name(&long), None, "49 bytes");
}
