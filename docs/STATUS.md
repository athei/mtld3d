# Status

What mtld3d implements, what it does not yet, what it never will, and the
divergences from D3D9 it keeps on purpose. The tested games are in
[`GAMES.md`](GAMES.md); the end-to-end suite's coverage is in
[`COVERAGE.md`](../windows/tests/COVERAGE.md).

## Supported

- Shader models 1.x through 3.0, translated from DXSO to MSL, or to Metal's
  bitcode (AIR) with `shader.language = air`. What each shader is translated
  from is cached on disk by content hash and serves both languages.
- The fixed-function pipeline: lighting, texture-coordinate generation
  (camera-space normal, position and reflection vector, and sphere map), the
  texture-stage cascade (CURRENT/TEMP registers, per-stage constants,
  DOTPRODUCT3 color and alpha, MODULATEALPHA_ADDCOLOR,
  MODULATECOLOR_ADDALPHA, MODULATEINVALPHA_ADDCOLOR,
  MODULATEINVCOLOR_ADDALPHA, MULTIPLYADD and LERP with their third argument
  from `D3DTSS_COLORARG0`/`D3DTSS_ALPHAARG0`, premultiplied texture-alpha
  blending, and BUMPENVMAP and BUMPENVMAPLUMINANCE bump-environment mapping,
  for which `D3DUSAGE_QUERY_LEGACYBUMPMAP` accepts V8U8, V16U16 and Q8W8V8U8
  2D textures), vertex blending and range-based vertex fog. Table fog
  supports Z and W sources with LINEAR, EXP and EXP2; SM3 shaders own their
  fog.
- Every draw call and primitive type, point sprites, user clip planes, all
  sixteen vertex streams, hardware instancing.
- State blocks, occlusion and event queries.
- `D3DUSAGE_DYNAMIC` with `D3DPOOL_MANAGED` or `D3DPOOL_SCRATCH` is rejected
  with `D3DERR_INVALIDCALL` at 2D, cube and volume texture creation, for every
  format: the flag asks to drive the copy the device reads, which the managed
  pool keeps for the runtime and the scratch pool does not have at all.
- Signed Q16W16V16U16 textures use native RGBA16Snorm storage for 2D, cube
  and volume resources. All four lanes retain signed 16-bit samples without
  conversion. Render-target and sRGB usages are unavailable, and texture/cube
  AUTOGEN uses one actual level.
- A2R10G10B10 and A2B10G10R10 textures use native BGR10A2Unorm and
  RGB10A2Unorm storage for 2D, cube and volume resources, including all ten
  RGB bits and two alpha bits; blue is the low lane of the first and red of
  the second. Explicit mip chains and DEFAULT offscreen ColorFill are
  supported. Both render as 2D and cube textures and as single-sampled and
  multisampled `CreateRenderTarget` surfaces, with blending, write masks,
  read-back and StretchRect. A write under `D3DRS_SRGBWRITEENABLE` stays
  linear, since Metal has no sRGB twin of either. Display/backbuffer, sRGB
  and BUMP usages remain unavailable, and AUTOGEN uses one actual level.
  `CheckDeviceFormatConversion` answers yes for both to and from A8R8G8B8,
  while StretchRect between two offscreen plain surfaces of such a pair is
  `D3DERR_INVALIDCALL`, as for A16B16G16R16F.
- Signed Q8W8V8U8 textures use native RGBA8Snorm storage across 2D, cube and
  volume resources. All four channels, including alpha, retain signed values.
  Render targets and sRGB are unavailable; AUTOGEN texture/cube requests use
  a single-level fallback.
- Signed V16U16 textures use native 16-bit U/V storage across 2D, cube and
  volume resources. AUTOGEN requests on 2D/cube use the one-level NOAUTOGEN
  fallback; render-target and sRGB usages remain unavailable.
- `ColorFill` of a DEFAULT offscreen plain surface in V8U8, V16U16, Q8W8V8U8
  or Q16W16V16U16 writes each colour channel as the nearest nonnegative signed
  code, R, G, B, A into U, V, W, Q.
- DXT1 to DXT5 volume textures use native BC1, BC2 and BC3 3D storage in
  every pool, with short mips, slice filtering and sRGB sampling. DXT2 and
  DXT4 keep their identities and sample the stored blocks unchanged. ATI1,
  ATI2 and packed-YUV volumes stay SCRATCH-only, and render-target usage and
  mip autogeneration stay unavailable on volumes.
- ATI2 (3Dc) textures use native BC5 storage as 2D and cube textures in every
  pool, lock at a byte per texel (pitch `align(W, 4)`) and sample red and
  green as D3D9 reads them. Render-target, sRGB and mip-autogeneration usages
  are unavailable; ATI2 volumes and offscreen plain surfaces are
  SCRATCH-only, D3D8's system-memory image surfaces aside, which D3D8
  makes in ATI2. A level of a default-pool ATI2 texture locks without
  `D3DUSAGE_DYNAMIC`, as D3D9 lets it.
- Compressed (DXT1 to DXT5, ATI1, ATI2), integer and float formats, cube and
  volume textures, auto-generated mipmaps, `StretchRect` with format
  conversion and packed and planar YUV decoding, `GetDC`.
- Planar YV12 and NV12 as DEFAULT-pool offscreen plain surfaces: they lock at
  the 4-byte-aligned width with the chroma planes after the luma rows, and
  `StretchRect` decodes them (reduced-range BT.601) into any render target, at
  any size, and 1:1 into a colour offscreen plain. They are no texture, cube,
  volume or render-target format.
- Managed 2D texture publication through `AddDirtyRect`, including scaled
  mip regions. `NO_DIRTY_UPDATE` adds no publication after initialization;
  initial uploads and eviction retain their CPU source. Overlapping partial
  locks may still change bytes an earlier queued upload reads.
- Raw sampleable depth (INTZ, DF16, DF24), hardware shadow comparisons on
  standard depth formats, depth bias, the full two-sided stencil test, and
  GPU-only plain depth textures for RESZ destinations. Dynamic DEFAULT-pool
  D16, D24X8 and D24S8 textures support packed CPU locks, explicit mips and
  RESZ readback.
- Fetch4 gathers on 2D L8, L16, A8, R16F, R32F and raw-depth textures.
- Anisotropic filtering, LOD bias, sRGB read on the formats whose Metal
  counterpart has an sRGB twin and sRGB write into the render targets of
  those formats (the 8-bit four-channel ones, through the twin view, after
  the blender), which is what `D3DUSAGE_QUERY_SRGBWRITE` answers. Every other
  render target, L8, R5G6B5, A1R5G5B5, G16R16, A16B16G16R16 and the float
  formats, is written linear under `D3DRS_SRGBWRITEENABLE`, beside encoded
  targets of the same pass too. Alpha test, scissor,
  separate alpha blend, blend factor, write masks, native wireframe fill.
- Four render targets with independent formats and blending.
- The `NULL` FOURCC render target for depth-only passes: a surface or a
  render-target texture with no colour storage, single-sampled, paired with
  any depth format. Bound as render target 0 over a depth surface it takes no
  colour write, and its draws and clears reach the depth surface's extent and
  run at its sample count, whatever size the `NULL` target reports. A lockable
  one locks to a zeroed CPU buffer nothing reads, `ColorFill` of one and a
  colour `Clear` through one succeed without effect, and it is no
  `StretchRect` source or destination.
- Multisampling at 2x and 4x, 8x where the device offers it, and the ATOC
  alpha-to-coverage extension through `D3DRS_ADAPTIVETESS_Y`, plus AMD's
  `A2M1`/`A2M0` controls through `D3DRS_POINTSIZE`. `ALPHATESTENABLE` gates
  ATOC; A2M is an independent latch. Either request replaces alpha testing
  only on multisampled render targets. Both controls work independently
  of reported vendor; control writes preserve numeric point size.
- Windowed and fullscreen presentation of the implicit swap chain, mode
  enumeration, hardware and software cursors, MetalFX upscaling, HDR output.
- The gamma ramp of a fullscreen device. `SetGammaRamp` validates the ramp,
  keeps it for `GetGammaRamp`, and the present pass looks each channel up in
  it on the way to the drawable, the software cursor's sprite included. A ramp
  that changes nothing costs nothing, and `D3DSGR_CALIBRATE` is accepted and
  ignored, which is what a device without `D3DCAPS2_CANCALIBRATEGAMMA`
  answers. Readback is unaffected: the ramp is the display's transfer
  function, not part of the image the game drew.
- Every presentation interval: `DEFAULT` and `ONE` pace at the display rate,
  `TWO`, `THREE` and `FOUR` at the reported mode's refresh rate over two,
  three and four, and `IMMEDIATE` runs free. A fullscreen device whose mode
  names a refresh rate asks user32 for it, at the desktop's size too, and a
  rate user32 does not list leaves the mode as it is; without Wine's
  `EmulateModeset` the display then runs at that rate and vsync paces at it.
  A `Reset` at the desktop's size that drops a rate the device set, or names
  one user32 does not list after it, puts the registry mode back, as focus
  loss and leaving fullscreen do; a rate is restored only when the device
  set one. A rate this device set counts as in place when user32 reads it
  back within 1 Hz, so a device holding 59 Hz stays at a 60 Hz desktop rate
  after a focus round trip. With vsync the device also presents every Nth
  refresh when the display's rate is N times that rate, N of 2 or more,
  within 1 Hz per refresh; on any other display it follows the display's
  rate. `present.maxFps` lowers any of them.
- `present.clock`, off by default, for a game that counts presents as its
  clock: a vsync present (`DEFAULT` or `ONE`) is held to a clock at the
  configured rate, `TWO` to `FOUR` to every second to fourth tick, whatever
  the display runs, and `Present` returns on the ticks. The display shows
  each frame on its first refresh 4 ms or more after the tick; a clock
  faster than the display shows one frame per refresh and drops the rest.
  A frame that falls behind is still shown, a refresh late, and the frames
  after it with it; a frame is dropped for being behind only when the
  window's ring of 3 frames is full. Measured on a 120 Hz panel, a clock
  below the display's rate shows a frame 4 to 6 ms after its tick and
  drains a backlog by itself, 1 ms/s at a clock 1000 ppm below. A clock at
  or above the display's rate (120, 144 or 240 Hz on 120 Hz) has no spare
  refresh, so after a display hiccup it stays up to about 3.5 refreshes
  behind its ticks. `IMMEDIATE` is not clocked. Under the clock
  `present.maxFps` and a fullscreen mode's rate do not pace a vsync
  present.
- A maximum frame latency: `Present` returns only once the frame the
  device's latency counts back from has finished, so at most that many
  presented frames are outstanding: 3 by default, what an extended device's
  `SetMaximumFrameLatency` sets (1 to 30), or what `present.maxFrameLatency`
  names in place of either. A frame finishes when the GPU has finished its
  work and, when its present is paced (vsync, a divided interval or
  `present.maxFps`), once that present was shown or discarded, waited for at
  most a second after the GPU work, or three present durations under a
  slower `present.maxFps`; a present under `present.clock` finishes at its
  tick. A hidden, minimised or covered window shows
  nothing, so the display does not pace it; mtld3d holds its paced presents
  to the same pace itself, so such a window presents no faster than a shown
  one. So it does for a window that reads visible while the display shows
  none of its last paced presents, until it shows one. A device has one
  presenter thread and one show thread, so once a device presents into more
  than one window, a frame held to a clocked window's tick or to a hidden
  window's pace, or a clocked window's `nextDrawable` waiting out its 1 s
  timeout, would hold back the presents into its other windows. That delay
  is latent: a device has one layer, so every present goes into the device
  window (Additional swap chains under *Not implemented yet*). It becomes
  reachable with [#1198](https://github.com/athei/mtld3d/issues/1198), and
  [#1397](https://github.com/athei/mtld3d/issues/1397) tracks it. A
  window's clock schedule is the window's, not a device's, so two devices
  presenting into one clocked window take alternate ticks, each at half the
  rate.
- `D3DCREATE_MULTITHREADED`: a device created with it, and every object it
  creates, may be called from any thread; each entry point holds a reentrant
  per-device lock, and a device created without the flag pays nothing.
- Several devices alive at once, each on its own window, each owning its
  display state on the unix side.
- D3D9Ex. `Direct3DCreate9Ex` hands out an `IDirect3D9Ex`, and every device
  it creates, through `CreateDeviceEx` or the base `CreateDevice`, is an
  `IDirect3DDevice9Ex` whose swap chain is an `IDirect3DSwapChain9Ex`. An
  extended device refuses `D3DPOOL_MANAGED`, takes a `pSharedHandle` on a
  single-level system-memory texture or offscreen plain surface as user
  memory, reports `WHQLLevel` 1 and a `GetAvailableTextureMem` that does not
  shrink, and accepts the FLIPEX and OVERLAY swap effects and up to 30 back
  buffers: they pass validation, and the device keeps a texture per back
  buffer and one front buffer and rotates them, as it does for `FLIP`. Its default-pool
  `CreateTexture` with a `pSharedHandle` slot holding a handle opens the
  texture a Direct3D 11 device of the same process shared under it, where
  that runtime shares its textures through Metal, as a single level of
  A8R8G8B8 or X8R8G8B8 with usage 0 or `D3DUSAGE_RENDERTARGET`: both
  runtimes draw into and read one storage, which keeps the extent it was
  created at under `render.scale` and `render.panelFit`. The same create,
  and a default-pool `CreateOffscreenPlainSurface`, with a slot holding null
  and that shape creates a shared texture: the slot gets a D3DKMT global
  handle that another D3D9Ex device of the process opens as the same
  storage, until the texture's final release. The handle's record has the
  layout DXMT's Direct3D 11 reads, which no test here opens. A slot
  holding a handle opens an offscreen plain surface as it opens a texture.
  Every other default-pool create with a slot holding null succeeds
  unshared, leaves the slot null and warns once, as DXVK does. An extended
  device's `Reset` and `ResetEx` keep the device state, the default-pool
  resources and an open scene, rebind only the targets and the viewport
  extent, leave a back buffer or depth surface the application holds on the
  old surface, and change nothing when they refuse a request. `StretchRect`
  copies between two whole default-pool surfaces of one format and size,
  and `SetPriority` takes the default pool. The adapter reports its modes,
  its display mode and its LUID through the extended calls. `ComposeRects`,
  `WaitForVBlank`,
  `CheckResourceResidency`, the GPU thread priority pair,
  `GetLastPresentCount` and `GetPresentStats` succeed without doing
  anything, each logged once, `GetPresentStats` filling the 28 bytes the
  structure has in a 32-bit process and the 32 it has in a 64-bit one, and
  `SetConvolutionMonoKernel` answers `D3DERR_INVALIDCALL`. Both kinds of
  device take `D3DPOOL_MANAGED_EX` (pool 6) as `D3DPOOL_MANAGED`, and an
  extended device, which refuses `D3DPOOL_MANAGED`, accepts it; such a
  resource reports `D3DPOOL_MANAGED`.
- Every named export of Windows' `d3d9.dll` apart from the 9On12
  factories, so a proxy `d3d9.dll` that forwards each name through the
  address it resolved forwards to null only for those two. `DebugSetMute`,
  `DebugSetLevel`, `Direct3D9EnableMaximizedWindowedModeShim`, `PSGPError`
  and `PSGPSampleTexture` do nothing, the two that return a value returning
  0. Every export Windows' d3d9.dll has sits at the ordinal Windows gives
  it, on every PE build, and ordinal 16 is the unnamed
  `Direct3D9ForceHybridEnumeration`, which does nothing either.
- Direct3D 8 for 32-bit games, as a `d3d8.dll` that converts each call and
  runs it on mtld3d's `d3d9.dll`: the D3D8 device, swap chains, resources,
  state blocks, vertex and pixel shaders (`vs_1_x`, `ps_1_x`, with D3D8's
  declaration tokens and the fixed-function `SetVertexShader(FVF)`),
  `CopyRects`, the cursor, gamma and caps cut to the flags D3D8 defines.
  `ValidateVertexShader` and `ValidatePixelShader` check the version against
  the caps. `d3d8.dll` exports Windows' five names at Windows' ordinals;
  `DebugSetMute` does nothing and `Direct3D8EnableMaximizedWindowedModeShim`
  answers 0. A `D3DCREATE_MULTITHREADED` device takes the D3D9 device's API
  lock for each D3D8 call, so a call that makes several D3D9 calls is one
  unit for other threads. Every D3D9 behaviour this list and the next
  sections give carries over to it, the kept divergences included. A
  default `make install` leaves it out of a Wine (`docs/BUILDING.md`). The
  native `libd3d9.dylib` runs the same frontend over its own D3D9 through
  `Direct3DCreate8` (`NATIVE.md`).

## Not implemented yet

Each fails cleanly, with an absent cap bit or a documented error return,
unless its entry says otherwise.

- Point polygon fill: Metal has no point-fill mode, so the state is warned
  once and drawn solid.
- Dynamic depth textures outside DEFAULT-pool 2D D16, D24X8 and D24S8,
  including dynamic depth attachments, remain unavailable. Depth textures
  have no vertex sampling. Automatic mip-generation requests use the
  single-level `D3DOK_NOAUTOGEN` fallback.
- A colour target and a depth surface on different grids under
  `render.scale`. A pass through an unscaled render target 0 over a depth
  surface `render.scale` reduces draws and clears into an unscaled copy of
  the surface, carried in and back by a nearest-texel transfer, so its depth
  lands on the pixels D3D9 reports, a 1x1 render target 0 left unwritten and
  a depth or stencil `Clear` by rect or viewport past the colour target
  included. A level of a sampleable depth texture (INTZ, DF16, DF24) takes
  the same copy, and a draw that samples that texture while the copy stands
  in for it reads the copy's depth. Two such depth surfaces keep the scaled
  grid, each warned once: a multisampled one, which the transfer cannot
  write, and a face of a cube depth texture, since the transfer addresses
  one 2D slice. A scaled colour target over a depth surface at another scale
  (unscaled, or scaled for another back-buffer size, which `render.panelFit`
  can leave behind a resize) writes and tests that surface on the colour
  target's grid, and
  a depth or stencil `Clear` by rect or viewport past the colour target keeps
  the colour target's extent there, each warned once. A whole-surface depth or
  stencil `Clear` reaches the whole depth surface at any scale, and at the
  identity scale every shape reaches it as D3D9 does.
- A `NULL` render target 0 beside real render targets 1..3, or with no depth
  surface: its passes attach the depth surface alone, so draws through it
  write no colour to render targets 1..3 and a `Clear(D3DCLEAR_TARGET)`
  leaves them uncleared, and with no depth surface its draws are dropped.
  D3D9 defines neither shape; a reference driver renders into the extra
  targets at their extent. Each case is warned once.
- Additional swap chains: `CreateAdditionalSwapChain` checks the swap
  effect, the back-buffer count and the presentation interval as
  `CreateDevice` and `Reset` do, for the kind of device it is called on,
  refuses a lockable back buffer that is also multisampled as they do. Its
  back buffer is a colour target of its own at the size and multisample type
  it asked for, lockable when it asked for that, and its `Present` shows that
  back buffer. It reports A8R8G8B8 when asked for that and X8R8G8B8 for every
  other format, as the implicit back buffer does, warned once. A device has
  one layer, though, so a chain that names another window presents into the
  device window, warned once, and a chain's `PresentationInterval` is reported
  by `GetPresentParameters` but does not pace its `Present`: the layer paces
  at the device's interval, warned once when the two differ. A device that has
  made an additional swap chain keeps its own back buffer across a later
  `WM_SIZE`, as D3D9 does.
  Within an additional swap chain every back-buffer index hands back the
  same surface object over one texture, so a `StretchRect` that stretches
  between two of them is refused as a stretch inside one surface (see the
  kept divergences below).
- The implicit swap chain's back buffers. A chain that flips (every chain
  but `D3DSWAPEFFECT_COPY` and a windowed `D3DSWAPEFFECT_DISCARD` with one
  back buffer) keeps one texture per back buffer and one for the front
  buffer, and `Present` moves each back buffer down one index, back buffer 0
  to the front buffer and the front buffer to the last index, as D3D9 does.
  `GetBackBuffer` hands back a surface per index, and a render target bound
  to an index follows that index across `Present`.
- `Present` arguments: a source rect, a destination rect, a destination
  window override and a dirty region are accepted on
  `IDirect3DDevice9::Present` and `IDirect3DSwapChain9::Present` and ignored,
  each warned once; the whole back buffer is presented across the device
  window.
- SM3 linkage limits. A `ps_3_0` links at most `MAX_LINKED_INPUTS` (eight)
  input semantics outside the fixed-function varyings (NORMAL, TANGENT,
  COLOR2 and the like); a ninth and later read zero, warned once. A
  pretransformed (XYZRHW, POSITIONT) draw feeds a `ps_3_0` the declaration's
  elements by semantic, at most eight of them besides the position, colours,
  texture coordinates and point size, the rest reading zero, warned once.
  Two of its inputs keep the fixed-function value instead, both unverified
  against Windows: TEXCOORDn is the set stage n's `D3DTSS_TEXCOORDINDEX`
  routes, which is the declaration's TEXCOORDn unless the index was changed,
  and FOG reads the specular alpha while fog is enabled with both fog modes
  NONE, where the fixed-function pixel stage reads its fog factor.
- Timestamp, timestamp frequency, timestamp disjoint and other niche query
  types: capability probes and creation report `D3DERR_NOTAVAILABLE`.
- The fixed-function texture operation `D3DTOP_PREMODULATE`: absent from
  `TextureOpCaps`, and a stage that names it is warned once and runs as
  `D3DTOP_SELECTARG1`. WARP and the reference rasterizer also multiply the
  colour of a `D3DTA_CURRENT` in the next stage by the texture of that stage,
  and differ about its alpha.
- DEFAULT offscreen cross-format `StretchRect` outside the narrow normalized
  codecs and A16B16G16R16/A32B32G32R32F into A8R8G8B8 returns
  `D3DERR_INVALIDCALL`. Wide-to-wide conversion and offscreen scaling remain
  unsupported. Render-target conversion uses its separate GPU path.
- Planar YUV (YV12, NV12) outside the DEFAULT pool: SYSTEMMEM, SCRATCH and
  MANAGED offscreen plains are rejected with `D3DERR_INVALIDCALL`, and so is
  `UpdateSurface` with a planar endpoint. A YV12 surface of odd height is
  rejected as well, because the origin of its U plane is not pinned by any
  reference. Planar chroma is never filtered: `D3DTEXF_LINEAR` filters luma
  and replicates each chroma sample over its 2x2 block. `ColorFill` of a
  packed or planar YUV surface succeeds and leaves it unfilled.
- Packed YUV (YUY2, UYVY) textures: nothing decodes them when they are
  sampled, so `CheckDeviceFormat` answers `D3DERR_NOTAVAILABLE` for every
  texture query and only a `D3DPOOL_SCRATCH` texture creates. They remain
  offscreen plain surfaces, and a DEFAULT-pool one is a `StretchRect` source
  that decodes into any render target and 1:1 into a colour offscreen plain.
- A write through a level-0 lock of a `D3DPOOL_MANAGED` texture that runs
  on into the rest of its mip chain. Each level has its own staging
  allocation, a lock hands out the locked level's, and an unlock dirties
  only that level, so the lower levels never receive the data. Where the
  chain is longer than level 0's allocation, which is padded to 16 KiB, the
  write runs past it, so this one does not fail cleanly. The
  `visual.c/test_mipmap_upload` site of Wine's tests fails on it; no title
  run here needs it.
- Scaled, sub-rect or converting depth-to-depth `StretchRect`: only the
  whole-surface 1:1 copy between same-format DEFAULT-pool depth surfaces
  works, multisample resolve included.
- D3D9Ex shared resources other than a single-level A8R8G8B8 or X8R8G8B8
  texture or offscreen plain surface. A `pSharedHandle` slot holding null
  on a default-pool cube or volume texture, buffer, `CreateRenderTarget`,
  `CreateDepthStencilSurface`, or on a texture of another level count,
  format or usage, creates the resource unshared and leaves the slot null,
  warned once, as DXVK does; Windows creates them shared, except an index
  buffer (see "Kept divergences"). A slot holding a handle on one of
  those answers `D3DERR_NOTAVAILABLE`. `Caps2` leaves `CANSHARERESOURCE`
  off. An export that fails (no D3DKMT device, no Metal port) still
  succeeds: the texture is created, the slot stays null, and the failure is
  warned once. An NT handle is not opened: it answers
  `D3DERR_INVALIDCALL`. An opened texture has limits of its own: a keyed
  mutex the shared texture carries is not acquired, warned once; nothing
  orders the two runtimes' GPU work on it beyond what the application waits
  for; and on another device it draws nothing, warned once. The
  `D3DFMT_D32_LOCKABLE` and `D3DFMT_S8_LOCKABLE` depth formats are refused
  on extended devices as on plain ones, as DXVK refuses both on every device.
- SM3 relative addressing of anything but the float constants: an input
  read through the loop counter (`v[aL]` in `ps_3_0` and `vs_3_0`) and a
  `vs_3_0` output written through it (`o[aL]`). A shader that writes
  `o[aL]` fails `CreateVertexShader` with `D3DERR_INVALIDCALL`; one that
  reads `v[aL]` is created, but its translation fails with a logged error
  and its draws are left out, so this one does not fail cleanly. No known
  title needs either.
- A draw that samples the colour render target it is drawing into (a
  feedback loop) has no hazard handling, and nothing detects the bind, so
  this one does not fail cleanly. Metal leaves the result undefined, and an
  Apple GPU returns the target's contents from before the pass began rather
  than the pixels the pass has written. Depth has this handled: a draw that
  samples the bound depth attachment reads a snapshot copy
  (`depth_snapshot_for_sampling` in `unix/unix/src/encoder.rs`). Colour
  has no equivalent. DXVK detects the bind and resolves it; it is not built
  here because no known title needs it.

### The native build

`libd3d9.dylib` for a macOS host (`docs/BUILDING.md`) presents into the
`NSView` the application names. [`NATIVE.md`](../NATIVE.md) is its contract
with the host: what each item below returns and what it asks of the host.
`make test` runs the end-to-end suite against it (`test-e2e-native-d3d`):
the portable tests and the native-only ones of
`windows/tests/tests/e2e/native/`; a test that fails against it for a bug an
issue tracks is listed in `windows/tests/known-failures/native-d3d.txt`. It
does less than the build Wine loads:

- No fullscreen: `Windowed = FALSE` is refused, and the host owns fullscreen.
- No window procedure: the back buffer follows the view's size.
- The cursor is an `NSCursor` over the device's view alone; `cursor.software`
  and `SetCursorPosition` have no effect.
- A device window that is no `NSView` is refused.
- `GetDC` is refused.
- No shared texture is opened or created: a slot holding null creates the
  resource unshared and leaves the slot null.
- The capture hotkey is not read, which is logged once.
- App profiles match only by a Steam app id: a host has no PE version
  resource and no PE header, so only the `csgo`, `dungeon-siege-2`,
  `left4dead` and `postal2` profiles can match, `dungeon-siege-2` and
  `postal2` by their Steam identity alone.
- No adapter monitor, and a zero adapter LUID.
- Five exported symbols, the three factories (`Direct3DCreate9`,
  `Direct3DCreate9Ex`, `Direct3DCreate8`), `mtld3d_set_lock_memory_source`
  and `mtld3d_set_max_fps`, and one copy of the library per process.
  Of `d3d8.dll`'s exports only `Direct3DCreate8` is there.
- The unix side's latency-critical activity is declared in the host process.
- No crash handler and no panic hook are installed: the process's signals
  are the host's, and a panic in the library aborts the process.
- `CreateDevice`, `Reset`, `CreateAdditionalSwapChain` and the device's last
  `Release` wait for the main thread when another thread calls them
  (`docs/ARCHITECTURE.md`).

## Deliberately not implemented

- A 64-bit `d3d8.dll`: D3D8 games are 32-bit, and Wine builds no 64-bit
  d3d8 either, so `d3d8.dll` is built for i686 alone. The native
  `libd3d9.dylib` exports `Direct3DCreate8` for an arm64 host
  (`NATIVE.md`).
- D3D9On12: `Direct3DCreate9On12` and `Direct3DCreate9On12Ex` are not
  exported and there is no bridge behind them. It maps a D3D9 device onto a
  D3D12 device, which has no counterpart here. An export that created a
  plain interface would hand a caller that asked for the bridge a device
  answering `E_NOINTERFACE` for `IDirect3DDevice9On12`, which such a caller
  does not expect; with no export it sees a d3d9.dll without the bridge.
- Physical display-mode switching: the mode is meant to stay virtual, see the
  [Fullscreen](../INSTALL.md#fullscreen) section of `INSTALL.md`.
- Device loss on focus changes: no exclusive mode is taken, so a focus
  change loses nothing, and `TestCooperativeLevel` reports `D3D_OK` across
  it. A device is lost only when the layer itself fails: a frame that
  cannot be encoded or submitted to Metal, such as a depth transfer whose
  private planes cannot be allocated, latches `D3DERR_DEVICELOST`. A frame
  whose commands cannot be recorded because the layer's own command buffer
  could not grow latches `E_OUTOFMEMORY` instead. Every later call that
  reports device state, `TestCooperativeLevel` and `Reset` included,
  returns the latched code until the device is released, and the log names
  the step that failed first. A failed device drops its open frame at each
  `Present`, and its final `Release` destroys the render targets and depth
  surfaces released after the failure. There is no recovery short of
  creating a new device. An extended device keeps the same latch with the
  answers D3D9Ex documents: `TestCooperativeLevel` answers `D3D_OK` whatever
  the latch holds, while `Present`, `PresentEx`, the swap chain's `Present`,
  `CheckDeviceState`, `Reset` and `ResetEx` return the latched code, with
  `E_OUTOFMEMORY` reported as `D3DERR_OUTOFVIDEOMEMORY`, the out-of-memory
  code `PresentEx` and `CheckDeviceState` document, and neither reset clears
  it. A `Reset` the layer could not complete, which leaves a plain device
  answering `D3DERR_DEVICENOTRESET` from `TestCooperativeLevel`, shows on an
  extended device only as that code from `Present`, `PresentEx` and the swap
  chain's `Present`; `CheckDeviceState` does not report it.
  `D3DERR_DEVICEREMOVED`, which tells a D3D9Ex application to create a new
  device, is not used: one latch serves both kinds of device, and an
  extended device keeps the code a plain one reports, `D3DERR_DEVICELOST`,
  which `CheckDeviceState` documents as a lost device.
- Software paths: no reference rasterizer and no `RegisterSoftwareDevice`;
  the default Metal device is the only adapter. A software or mixed vertex
  processing device runs its vertices on the GPU like any other. What it
  changes is the vertex shader float constant file: 8192 rows instead of 256
  for `CreateVertexShader`, `Set`/`GetVertexShaderConstantF`, state blocks and
  relative reads of a shader that names a row past `c255`, with rows past
  `c255` bound through the upload ring. `SetSoftwareVertexProcessing`
  switches only what a mixed device reports (`GetSoftwareVertexProcessing`,
  `MaxVertexShaderConst`).
  The integer and boolean files stay at 16 registers, and
  `MaxVertexBlendMatrixIndex` stays at the hardware value. A relative read in
  a shader that `def`s constants and names no register past `c255` stops at
  `c255` on such a device too.
- Legacy remnants: N-patch and RT-patch tessellation, vertex tweening,
  palettized textures. Accepted or rejected per spec, non-functional.
- The depth formats `D15S1` and `D24X4S4`, whose one- and four-bit stencil no
  Metal format has: answered `D3DERR_NOTAVAILABLE` and refused by every
  create, as the reference implementations do.

## Kept divergences

Divergences from D3D9 kept on purpose because closing them costs frame time,
memory, or a game that relies on the looser behaviour. The rationale for each
is in [`CONFORMANCE.md`](../unix/conformance/CONFORMANCE.md#kept-divergences).

- `LockRect` serves a level of a non-dynamic DEFAULT-pool 2D texture, which
  D3D9 rejects. No knob.
- Under a `render.scale` below one, the last reported mip levels of a
  render-target or depth texture at the back-buffer size can share one rasterized
  level, so a write into one is seen by the others. No knob.
- `GetData(D3DGETDATA_FLUSH)` can answer a pending occlusion query at once
  instead of waiting for the GPU. `query.flushImmediate`, off by default.
- EVENT query polls queue the open frame even without `D3DGETDATA_FLUSH`,
  so a caller polling before Present can make progress. No knob.
- An EVENT query poll can answer completed at once instead of waiting for
  the GPU. `query.eventImmediate`, off by default.
- Depth is discarded at every `Present` on a surface nothing samples. D3D9
  keeps it unless the game sets `D3DPRESENTFLAG_DISCARD_DEPTHSTENCIL` or
  creates the surface with `Discard = TRUE`. Keeping it costs a store and a
  load of the depth surface every frame on a tile-based GPU. A game that
  tests against an earlier frame's depth without clearing reads undefined
  values. Stencil is not part of this divergence: a stencil plane written
  since its surface was created (a stencil clear counts) is kept across
  `Present`, and dropped only on a surface created with `Discard = TRUE` or
  on the surface bound when a swap chain with the flag presents. No knob.
- A frame that draws into a multisampled `D3DSWAPEFFECT_DISCARD` back buffer
  without clearing it starts on opaque black, unless nothing was drawn into
  the buffer between a mid-frame flush (a read-back, say) and its `Present`.
  D3D9 leaves the contents undefined, and DXVK shows an earlier frame, as
  this layer does without multisampling. No knob.
- A partial `Lock` of a dynamic vertex buffer without
  `D3DLOCK_DISCARD` returns a pointer a queued draw may still read. Index
  buffers are not part of this divergence and keep D3D9's behaviour: such a
  lock over the bytes queued draws read gets a fresh backing with every
  byte copied, or waits for those draws while another lock is open, and a
  NOOVERWRITE lock gets the same test against the draws queued before the
  last lock without that flag. For both buffer kinds, a DISCARD or plain
  whole-buffer lock taken while another lock is open, and while a queued
  draw still reads the buffer, gets a fresh backing: the earlier lock's
  pointer keeps addressing the old backing, which stays allocated until the
  last `Unlock`, and what the game writes through it reaches no later draw.
  No knob.
- A `D3DLOCK_DISCARD` lock of a DEFAULT-pool texture level, cube face or
  offscreen plain surface whose pages an upload still reads hands out fresh
  pages that hold a released resource's bytes, and the whole level uploads,
  so texels the caller leaves unwritten sample those bytes. D3D9 leaves the
  contents after `D3DLOCK_DISCARD` undefined. No knob.
- A DEFAULT-pool `D3DUSAGE_WRITEONLY` static buffer keeps no CPU copy once
  uploaded, so a read through the lock pointer sees zeros.
  `buffer.ignoreLockBounds` keeps the copy. `buffer.drawTimeUpload` keeps it
  too and uploads at the draw instead of at `Unlock`, so writes a title makes
  through the pointer after `Unlock` reach that draw.
- A vertex or index buffer other than a DEFAULT-pool dynamic one uploads
  only the range its `Lock` names; native uploads the whole buffer except
  from `D3DPOOL_MANAGED`. `buffer.ignoreLockBounds` uploads the whole
  buffer.
- On an extended device, a DEFAULT-pool index buffer whose `pSharedHandle`
  slot holds null is created unshared and answers `D3D_OK`, as DXVK does;
  Windows 7 refuses it with `D3DERR_INVALIDCALL`. No knob.
- The window procedure carrying cursor realization, the windowed
  auto-resize and the restore of a fullscreen window on `SC_RESTORE` is the
  device window's, and follows a `Reset` that names another window; D3D9
  subclasses the focus window instead. No knob.
- A fullscreen device that only `D3DPOOL_MANAGED` textures still hold leaves
  fullscreen at the `Release` that left it so; D3D9 keeps it fullscreen until
  the last texture goes. No knob.
- A fullscreen cursor is the system cursor at every bitmap size, except while
  the game hides the Win32 cursor and calls `SetCursorPosition`: the overlay
  then draws it there and the pointer stays. The reference implementations
  decide by size: 32x32 is the system cursor, hidden with the Win32 one, and
  any other size is drawn into the frame. No knob.
- A rejected `Reset` leaves render target 0 on the back buffer and the
  depth stencil on the implicit surface, as a successful one does, where
  the reference implementations leave both unbound; what D3D9 itself
  leaves there is not observable. No knob.
- A texture whose Metal allocation is refused at an extent within the
  reported limits still creates: its Metal texture is made on the encoder
  thread after `CreateTexture`, `CreateCubeTexture` or `CreateVolumeTexture`
  has returned `D3D_OK`, so the refusal is logged and the texture samples as
  opaque black, where D3D9 answers the create with an out-of-memory error.
  No knob.
- `D3DRS_MULTISAMPLEANTIALIAS = FALSE` is ignored. No knob.
- The final colour of a `ps_1_x` shader and the result of every fixed-function
  texture stage are limited to 0 to 1 only with `shader.language = air`. The
  limit comes ahead of the alpha test, the fog and the sRGB encoding. The MSL
  shaders have none for the `ps_1_x` colour, and none for a stage that selects,
  multiplies or blends, which shows with a texture of a float or signed
  format. No knob beyond that key.
- With multisampling a triangle can cover a pixel and miss its centre. D3D9
  keeps every colour from `ps_2_0` on and every input declared with `_centroid`
  to the covered part of the pixel, which happens only with
  `shader.language = air`. The MSL shaders interpolate to the centre, where a
  value can leave the range of the triangle's corners. The colours the texture
  stages read come from the centre with both; the shaders in AIR limit what a
  stage makes of them. No knob beyond that key.
- `D3DTOP_BUMPENVMAPLUMINANCE` scales the colour of the next stage's texel and
  leaves its alpha only with `shader.language = air`. The MSL shaders scale
  the alpha too. No knob beyond that key.
- `logp` of `vs_1_1` gives the exponent, the mantissa, the logarithm and one
  only with `shader.language = air`. The MSL shaders put the logarithm in every
  lane, as later models do. No knob beyond that key.
- The power of the whole part in `expp` of `vs_1_1` is exact on every GPU only
  with `shader.language = air`. The MSL shaders take it from `exp2`, which can
  be a last bit off, and an address register that rounds it down is then a row
  too low. No knob beyond that key.
- A point or spot light reaches a vertex exactly at the end of its range at
  every distance only with `shader.language = air`. The MSL shaders compare the
  range with a root that can be a last bit too long, and leave the vertex dark
  at some distances. No knob beyond that key.
- A normal keeps the numbers of the vertex where the determinant of the world
  matrix times the view is zero, and takes the inverse of every other matrix,
  only with `shader.language = air`. The MSL shaders multiply it with the matrix
  up to a determinant of 1e-12. No knob beyond that key.
- The diffuse light of a normal longer than one counts in full, and only the
  sum of the lights is limited, with `shader.language = air`. The MSL shaders
  limit `N.L` of each light to one. No knob beyond that key.
- The alpha of a lit specular colour is the alpha of the specular material, or
  of the vertex colour that stands for it, only with `shader.language = air`.
  The MSL shaders multiply it with the highlight and the alpha of the light. No
  knob beyond that key.
- `D3DTSS_TCI_SPHEREMAP` gives a coordinate of two components, so the third
  row of the texture matrix moves it and a projected one without a matrix is
  divided by `y`, only with `shader.language = air`. The MSL shaders give it
  three: the fourth row moves it, and the divisor is zero. A reflection along
  the view axis has the centre of the map in AIR and no number in MSL. No knob
  beyond that key.
- With `D3DRS_LOCALVIEWER = FALSE` a reflection vector and a sphere map reflect
  the view axis at every vertex only with `shader.language = air`. The MSL
  shaders reflect the direction from the eye to the vertex. No knob beyond that
  key.
- The normal of a blended vertex goes through the 3x3 block of each matrix,
  where D3D9 takes the inverse transpose of each. The two differ for a matrix
  that scales or skews. No knob.
- A `D3DSAMP_BORDERCOLOR` other than transparent black, opaque black or
  opaque white reads as opaque black under `D3DTADDRESS_BORDER`; D3D9
  returns the colour the game set. No knob.
- `ATI1` creates as a 2D texture in every pool and as an offscreen plain
  surface in every pool a plain surface takes, while every format query
  answers `D3DERR_NOTAVAILABLE` for it, and its lock reports the BC4 block
  pitch rather than the pitch D3D9 reports for the format. No knob.
- `D16_LOCKABLE` and `D32F_LOCKABLE` create as the auto depth-stencil and as
  a depth-stencil texture, on a 32-bit float depth, while every depth query
  answers `D3DERR_NOTAVAILABLE` for them: a `LockRect` of the depth surface
  fails, warned once. They are single-sampled; a multisampled swap chain
  refuses them, as `CheckDeviceMultiSampleType` does. A standalone
  depth-stencil surface in either format is refused, as before. No knob.
- `CreateDevice` and `Reset` accept any back-buffer format and present a
  BGRA8 back buffer for every one but A8R8G8B8 and X8R8G8B8, which
  `GetDesc` then reports as X8R8G8B8, where D3D9 refuses a format outside
  its back-buffer set and keeps a 16-bit one. `CheckDeviceType` offers that
  set only. No knob.
- `CheckDeviceFormatConversion` answers no for A2R10G10B10 to X8R8G8B8 and
  R5G6B5, which StretchRect converts and the reference implementations
  answer yes for. Native drivers do not offer the format as a windowed back
  buffer, and `CheckDeviceType` has to agree with this query. No knob.
- On a scaled desktop the adapter mode list leaves out every size larger
  than the panel on either axis but keeps the desktop's own, which is larger
  and stays the adapter display mode, where a driver lists no mode above
  the panel. A fullscreen request for a size left out follows the window.
  The list describes the primary display only. No knob.
- On a screen scaled down to its panel, a back buffer larger than the panel
  on either axis (a maximized window, or fullscreen at the desktop size)
  rasterizes at back buffer x panel / backing per axis, and so do the
  render targets and depth surfaces the game creates at its size, apart
  from a shared texture it opens. D3D9 renders at the back-buffer size;
  what the game reads back is resampled from the smaller image. The ratio
  assumes the back buffer fills the window's pixels, so a windowed back
  buffer above the panel that differs from its client area renders below
  the panel's share of the window (3840x2160 in a 4112x2658 window renders
  3227x1815). `render.panelFit`, on by default.
- With `display.maxResolutions` set, the adapter mode list and the main
  module's `EnumDisplaySettings` offer at most that many sizes, the largest
  ones and always the desktop's, where a driver lists every mode it has. The
  World of Warcraft profile sets it to 32, the entries its resolution menu
  holds. `display.maxResolutions`, off by default.
- A windowed device's `SetGammaRamp` is stored and reported back but changes
  nothing on screen, where D3D9 ramps the whole desktop. Only the implicit
  swap chain carries a ramp. No knob.
- Metal may add the sums of a pixel shader in another order than the shader
  does, and round the product of a `mad` or not. A small number next to two
  large ones that cancel can get lost. With `shader.language = msl` a `mad` is
  always fused and keeps its place, and with `air` only in a pixel shader that
  writes the depth. So two shaders, or two variants of one, can disagree on a
  pixel within a rounding of a `texkill` or of the alpha reference, and a pass
  at equal depth can leave out a pixel another one drew. That is derived and was
  not seen. No knob beyond that key.
- A sample or a derivative that only some pixels of a quad run can use a wrong
  level or slope, because Metal leaves derivatives undefined there. With
  `shader.language = air`, `dsx`, `dsy` and unbiased 2D samples of an input
  use the slope of the whole quad, except of `vPos` in a target scaled by
  `render.scale` and of the depth in its last lanes. Such a sample names its
  slope, and close to the middle between two mip levels Metal can round to the
  other one than for a sample outside a branch. Samples with a bias, be it the
  instruction's or the sampler's `D3DSAMP_MIPMAPLODBIAS`, of a cube or a
  volume, or at a computed coordinate do not have that slope. To take those
  ahead of the branch would cost what the branch saves.
- A draw whose shader library or render pipeline is still building is left
  out of its frame when everything it depends on is rebuilt every frame
  (targets, the back buffer included, and depth or stencil planes cleared
  in this frame and the one before), none of it was copied or sampled into
  kept content in the last 600 frames, and no occlusion query counts, and
  appears once the build lands; D3D9 draws every call in its frame. The
  discard-effect back buffer does not count as kept content, so a picture
  first drawn into a target cleared every frame and then put on an uncleared
  back buffer once can stay missing until it is drawn again. So can a
  picture drawn in the last of several cleared frames, when the frames after
  it no longer clear the target.
  Building inline stalls the frame for the length of a Metal compile.
  `shader.asyncCompile`, on by default.
- The fixed-function specular add clamps its sum to [0, 1] before fog
  blends it, as Microsoft's WARP and reference rasterizer draw it, where
  both reference implementations fog the unclamped sum. No knob.
- An extended device copies a create's user memory into the level once:
  `LockRect` then maps the layer's own copy at a 4-byte-aligned pitch, not
  the application's memory at its packed pitch, and a later write to either
  side does not reach the other. No knob.
- An extended device's present and state checks never answer
  `S_PRESENT_OCCLUDED` or `S_PRESENT_MODE_CHANGED`: no exclusive mode is
  taken, and a present into a covered window already skips the drawable.
  No knob.
- The `D3DPRESENT_*` flags of `PresentEx` and `IDirect3DSwapChain9::Present`
  are logged and not honoured: `DONOTWAIT` waits and `FORCEIMMEDIATE`
  follows the presentation interval. No knob.
- `GetDisplayModeEx` always reports the identity rotation, and the display
  mode `CreateDeviceEx` and `ResetEx` take is checked against the back
  buffer but not used: a fullscreen device sets the mode its back buffer
  names. No knob.
- A windowed device on a maximized window gets a back buffer of the
  window's client rect, not the size it asked for, on either kind of
  device: the window manager sizes a maximized window, as it does a
  fullscreen one. Wine's `d3d9ex.c` tests and a few `device.c` tests
  maximize their windows, so the `device.c/test_scissor_size` sites and 26
  of the `d3d9ex.c` sites read the window's size. No knob.
- An extended device leaving fullscreen puts its window back at the rect it
  had before the display mode was restored when anything but the window's
  own procedure moved it during the restore, so a move the application makes
  from another thread in that span is undone, where D3D9 keeps it. No knob.
- A fullscreen `Reset` that changes neither the display mode nor the window
  writes nothing to the window, so a window procedure installed over the
  device's own after entering fullscreen gets no style or position message
  from it, where the reference implementation sends seven. No knob.
- `GetRenderTargetData` from an X render target into a system-memory
  surface of its A counterpart (X8R8G8B8 into A8R8G8B8, X8B8G8R8 into
  A8B8G8R8, X1R5G5B5 into A1R5G5B5) copies the X padding into the alpha,
  where D3D9 reads it as one. No knob.
- Every back-buffer index of an additional swap chain is one surface object
  over one texture, so a write to one index shows in all of them, and a
  `StretchRect` that stretches between two indices is refused where D3D9
  copies it. The implicit swap chain keeps a texture per index. No knob.
- `GetRenderTargetData` and `GetFrontBufferData` into a system-memory
  surface or texture level answer `D3D_OK` when the queued copy later fails
  (a source the encoder cannot resolve, a destination it cannot wrap, a
  refused resolve or geometry, or a failed submission), and the destination
  keeps what it held, where a synchronous copy would answer
  `D3DERR_INVALIDCALL`. No knob.
- On a swap chain that copies (`D3DSWAPEFFECT_COPY`, or a windowed
  `D3DSWAPEFFECT_DISCARD` chain with one back buffer), `GetFrontBufferData`
  reads the back buffer at the call's place in the frame, not a front
  buffer: a call after `Present` and before the next frame first writes the
  back buffer returns the presented image, and a call after that write
  returns the frame being drawn. Keeping the presented image there would
  cost a copy of the back buffer every frame. A chain that flips keeps the
  presented image in its front buffer and returns it. No knob.
- A mixed vertex processing device in hardware mode draws with a vertex
  shader that names a register past `c255`, where D3D9 fails the draw. No
  knob.
- D3D8's `CopyRects` between two DEFAULT-pool surfaces is D3D9's
  `StretchRect` with no scaling and no filter, so a pair `StretchRect`
  refuses (a destination that is no render target, a format it does not
  convert) fails where D3D8 copies the bytes. No knob.
- D3D8's two cubic texture filters (`D3DTEXF_FLATCUBIC`,
  `D3DTEXF_GAUSSIANCUBIC`), which D3D9 dropped, filter linearly. No knob.
- D3D8's `D3DRS_ZBIAS` becomes D3D9's `D3DRS_DEPTHBIAS` at 1/65536 per
  step, one unit of a 16-bit depth buffer, negative toward the viewer,
  where a D3D8 driver chose its own scale. No knob.
- D3D8's `GetInfo` answers `S_FALSE` for every defined statistic, as for
  one a driver does not gather: the debug runtime's statistics are not
  kept. No knob.
- D3D8's `ResourceManagerDiscardBytes` evicts every managed resource,
  whatever byte count it asks for: D3D9 has no partial eviction. No knob.
- A D3D8 vertex declaration with tessellator tokens (`D3DVSD_TESSNORMAL`,
  `D3DVSD_TESSUV`, a tessellator stream) is refused by
  `CreateVertexShader`, warned once: the N-patch and RT-patch tessellation
  they feed is not implemented. No knob.
