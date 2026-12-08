# Fish Tank

A native macOS screensaver: a planted freshwater aquarium rendered in real time with Metal.
Everything is procedural (no image or model assets): fish, plants, stones, driftwood, sand,
caustics, volumetric light shafts, bubbles and floating particles.

Requires an Apple silicon Mac with Xcode (Swift + Metal toolchain), macOS 14 or later.

## Build

```bash
./build.sh
```

Produces `build/FishTank.saver` and `build/tankpreview`.

## Install

```bash
cp -R build/FishTank.saver ~/Library/Screen\ Savers/ && killall legacyScreenSaver
```

Then choose **Fish Tank** in System Settings → Screen Saver.

## Preview harness

```bash
./build/tankpreview                                  # window
./build/tankpreview snap 1920 1080 30 out.png        # offscreen frame at t=30s
./build/tankpreview bench 5760 3240 60               # GPU timing
```

`FISHTANK_CAM=x,y,z,tx,ty,tz` overrides the camera; `FISHTANK_CAM=species,dist,side` frames a fish
(species 0 neon tetra, 1 harlequin rasbora, 2 angelfish, 3 dwarf gourami).

## Layout

- `src/Shaders.metal` – all shading, post-processing
- `src/Renderer.swift` – passes: shadow map, 4x MSAA HDR, quarter-res volumetrics, bloom/DoF, tonemap
- `src/Scene.swift` – tank layout, species definitions
- `src/Geometry.swift` – procedural meshes (fish, rocks, driftwood, leaves)
- `src/Sim.swift` – schooling, bubbles, particles
- `src/FishTankView.swift` – `ScreenSaverView` host
- `harness/main.swift` – preview/snapshot/benchmark tool
