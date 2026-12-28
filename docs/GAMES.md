# Tested games

The games mtld3d has been run with, and how far each one gets. A profile
named in the table is a built-in set of options the game gets without any
configuration; [`app_profile.rs`](../windows/core/src/app_profile.rs) gives
the reason for each one.

| Game | Status |
| --- | --- |
| World of Warcraft 1.12 | Plays, `wow` profile, the primary target |
| World of Warcraft 3.3.5a | Plays, `wow` profile |
| Half-Life 2 | Plays |
| Team Fortress 2 | Plays, 64-bit, D3D9 renderer (launched without `-vulkan`) |
| Grand Theft Auto IV | Plays, `gta-iv` profile |
| Call of Duty: Modern Warfare 2 | Plays, 64-bit |
| Assassin's Creed II | Plays, with EaglePatch |
| Age of Empires II: HD Edition | Plays |
| Kane & Lynch: Dead Men | Plays |
| LEGO Indiana Jones: The Original Adventures | Plays, 32-bit |
| LEGO Indiana Jones 2: The Adventure Continues | Plays |
| League of Legends 4.20 | Plays |
| Need for Speed: Underground | Plays, 32-bit, with the Widescreen Fix |
| Need for Speed: Underground 2 | Plays, with the Widescreen Fix, ExtraOptions and XtendedInput |
| Need for Speed: Most Wanted (2005) | Plays, with the Widescreen Fix and ExtraOptions |
| Need for Speed: Carbon | Plays, with the Widescreen Fix |
| NosTale | Plays, 32-bit, windowed and DPI-unaware |
| Halo: Combat Evolved (PC, 2003) | Plays, launched with `WINE_LARGE_ADDRESS_AWARE=0` |
| Halo 2 | Renders, `halo2` profile |
| The Elder Scrolls IV: Oblivion | Options work with the `oblivion` profile, 32-bit; hangs after a save loads, with or without the profile |
| Fallout 3 | New Game starts with the `fallout3` profile, 32-bit; on Wine 11.18 or later without the `dsound` fix it crashes after the birth scene ([#1488](https://github.com/athei/mtld3d/issues/1488)) |
| Fallout: New Vegas | New Game starts with the `falloutnv` profile, 32-bit |
| Counter-Strike: Global Offensive (legacy) | Plays, 32-bit, `csgo` profile |
| Left 4 Dead | Plays, 32-bit, `left4dead` profile |
| POSTAL 2 | Plays, 32-bit, D3D8, `postal2` profile |
| Battlefield: Bad Company 2 | Plays, 32-bit, with Project Rome |
| RaceRoom Racing Experience | Not confirmed on this release, 64-bit |
| Max Payne | Plays, 32-bit, Direct3D 8 |
| Tropico 4 | Plays, 32-bit, with the `d3dx9_41.dll` of the game's DirectX redistributable |
| 3DMark05 | Runs end to end |
| Unigine Tropics | Runs |
| Gunmetal | Starts and benchmarks |
| Dungeon Siege II | Runs fullscreen with the `dungeon-siege-2` profile, 32-bit, reported by a contributor; windowed at 1024x768 or 1280x1024 it fails ([#1468](https://github.com/athei/mtld3d/issues/1468)) |
| The Witcher 2: Assassins of Kings Enhanced Edition | Plays, 32-bit, reported by a contributor |
| Caesar IV | Plays, as a [native Mac port](https://github.com/ostoich/caesar4-mac) on the native library, reported by the port's author |

Half-Life 2 and Team Fortress 2 call `Direct3DCreate9Ex`. Since v0.13.0
([#1088](https://github.com/athei/mtld3d/pull/1088)) they run on the D3D9Ex
device, and both rows were verified on it. `-nod3d9ex` on the command line
keeps them on plain D3D9. Every other game in the table that was checked
creates a plain device, apart from RaceRoom Racing Experience (below).

NosTale needs v0.13.0 or later. Before it, its characters drew with other
sprites' images.

NosTale draws its text with GDI into slots sized for 96 DPI, so it has to
run DPI-unaware. On a prefix above 96 DPI, a DPI-aware NosTale draws its
text larger. The slots clip it, and the text overflows its boxes. Do not
give its executable the `HIGHDPIAWARE` flag that
[`INSTALL.md`](../INSTALL.md#fullscreen) recommends for fullscreen, and do
not set that flag as the prefix default with `/ve`.

Play NosTale in a window. Its fullscreen mode keeps a windowed device and
changes the display mode. Under `EmulateModeset` on a prefix above 96 DPI,
its window then comes out larger than the screen.

Fallout 3 in a window keeps the cursor inside it, because the game opens its
DirectInput mouse in exclusive mode. `bBackground Mouse=1` under `[Controls]`
in `FalloutPrefs.ini` frees it.

The crash after Fallout 3's birth scene is a bug in Wine's `dsound.dll`, not in
mtld3d. Mach9 has the fix since 0.2.0. On a Wine without it,
`bEnableAudio=0` under `[Audio]` in `Fallout.ini` avoids the crash, and the
game then has no sound.

Left 4 Dead asks for fullscreen 640x480 on its first start. Without
`EmulateModeset` ([`INSTALL.md`](../INSTALL.md#fullscreen)) Wine lists only
the display's own sizes, which on a MacBook's built-in display include no 4:3
size. The intro video then fills only the top-left part of the screen, and
the game's 4:3 resolution list is empty.

RaceRoom Racing Experience draws its scene with a D3D9Ex device and its HUD
and in-car displays with a Direct3D 11 device of the same process, and
composites them through shared textures. It needs DXMT as that Direct3D 11
runtime, in a build whose DXGI adapter reports the LUID Wine reports, which
the game compares with the D3D9Ex adapter's. An earlier build of the
shared-texture support rendered the HUD and the displays in the game on a
contributor's machine; the build in this release has not been run in the game.

## Reporting a game

A game that fails or renders wrongly is tracked as a
[`game-compat`](https://github.com/athei/mtld3d/labels/game-compat) issue in
the [tracker](https://github.com/athei/mtld3d/issues); reports are welcome.
The [game report form](https://github.com/athei/mtld3d/issues/new?template=game-report.yml)
asks for what a report needs:

- the game, its version, and the Mach9, Wine or CrossOver version
- whether the problem also happens with Wine's own Direct3D 9 (wined3d), and
  how to test that
- the log from `mtld3d-logs` next to the game's executable
- for wrong rendering, a Ctrl+Shift+P capture taken at the moment it shows
  ([`ARCHITECTURE.md`](ARCHITECTURE.md#ctrlshiftp-three-frame-dump-and-gpu-capture)
  says how)
