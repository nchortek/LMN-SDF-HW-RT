<img width="900" height="600" alt="SDFMonumentWhale" src="https://github.com/user-attachments/assets/0ea5a1d4-e101-4682-bdc8-b3bc766c0e61" />
CSG to Hardware RT: Real-Time SDF Ray Tracing
================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Final Project**

* Nathan Chortek
  * [LinkedIn](https://www.linkedin.com/in/nathan-chortek/), [personal website](https://www.nathanchortek.com/)
* Luke Kwon
  * [LinkedIn](https://www.linkedin.com/in/hyukchekwon/), [personal website](https://luke-kwon.com/)
* Mark Melkumyan
  * [LinkedIn](https://www.linkedin.com/in/mark-melkumyan/), [personal website](https://www.marklikes.art/)
* Tested on: Windows 11, AMD Ryzen AI 9 HX 370, NVIDIA GeForce RTX 5090 Laptop GPU

<img src="img/sdf_demo_25mb.gif">
<img width="900" height="600" alt="SDfMonumentWhale" src="img/SDFMonumentWhale.gif" />
<img src="img/cover_path_traced.png">

## Overview

Dynamically changing SDFs are commonly represented as a CSG (a tree containing SDF primitives combined with boolean operators).

Rendering such SDFs poses a couple problems:
- It can be slow (most methods use sphere tracing, which requires repeatedly stepping along a ray, sampling the CSG at each step)
- It can be challenging to combine with common triangle-mesh rendering methods (rasterization, HW RT)

Sphere Tracing, Complex SDF Scene (Inigo Quilez), CSG

<img src="img/overview_sphere_tracing.png" height="200"> <img src="img/overview_complex_sdf.png" height="200"> <img src="img/overview_csg_tree.png" height="200">

Recent research papers have targeted these problems separately:

**Barbier et al. 2025:** Introduces Lipschitz Pruning, a technique that divides 3D space into a voxel grid, with each voxel storing a "pruned" subset of the CSG. This improves sphere tracers by accelerating sampling times, because a ray only needs to traverse the pruned subset stored in a given voxel rather than traversing the full CSG in order to obtain a sample.

**Söderlund et al. 2022, 2023:** Introduces methods for making SDFs compatible with HW RT by diving 3D space into a voxel grid, with each voxel storing SDF samples at each of its corners. Within a given voxel these corner samples can be used to solve for ray-surface intersections. The voxel grid is further divided into a sparse brick set (SBS), where each brick is an 8x8x8 grid of voxels. The bounding boxes of these bricks can then be computed, allowing bricks to act as primitives for HW RT acceleration structures. This is fast to trace and straightforward to combine with triangle meshes in a single scene, but editing the SDFs in the scene is difficult (unlike with CSGs).

Our project combines these papers into a single system:

SDFs are represented as CSGs, which we then prune to accelerate sampling (using the Lipschitz method/source code). We then add a brick bake compute pass, where we sample the pruned CSG grid in order to construct the sparse brick set from Söderlund et al., allowing us to use HW RT for rendering.

The payoff is a renderer that can render dynamically changing SDFs using HW RT, which means compatibility with triangle meshes and efficient scaling with increasing samples per pixel.

## Background

### Pruning Trees

**Paper:** Lipschitz Pruning (Barbier et al. 2025)

**Relevant data structures:** Constructive Solid Geometry (CSG)

**Problem:** In normal sphere tracing, each ray samples all parts of the SDF.

**Solution:** Create a pruned tree where each ray only samples a local neighborhood of the SDF.

Input Smooth CSG Tree vs. Pruned Tree (figure from Barbier et al. 2025)

<img src="img/background_pruned_csg.png" width="400">

### Brick Sets

**Papers:** Ray Tracing of Signed Distance Function Grids (Hansson Söderlund et al. 2022), Tight Bounding Boxes for Voxels and Bricks in a Signed Distance Field Ray Tracer (Hansson-Söderlund & Akenine-Möller 2023)

**Relevant data structures:** Voxels --> Brick --> Sparse Brick Set
- Voxel: samples the SDF 8 times (once per corner)
- Brick: 8x8x8 voxel groups
- SBS: group of bricks; skip empty regions

**Problem:** SDFs aren't compatible with hardware RT cores.

**Solution:** Bake the SDF into voxels, group voxels into bricks, pass the bricks' bounding boxes to a BLAS. This is similar to marching cubes, but with no meshes involved.

A Voxel's 8 Corner Samples and the Surface They Define (figure from Hansson Söderlund et al. 2022)

<img src="img/background_voxel_samples.png" width="400">

## Pipeline

Every frame, the whole pruning chain runs before tracing, so the renderer always reflects the current state of the CSG:

**CSG --> Prune --> Brick Bake (w/ Tight AABBs) --> BLAS/TLAS Rebuild --> Trace**

### Prune

The CSG tree is uploaded to the GPU, and the pruning compute shaders (ported from the Lipschitz Pruning source code) divide the scene's domain into a grid of cells, storing a local (pruned) CSG tree for each one. Sampling the SDF at a point then only evaluates the few nodes that are active in that point's cell.

### Brick Bake

A compute shader samples the pruned CSG at the corner of every voxel and saves the results in groups of bricks. Because it samples the pruned trees instead of the full CSG, baking is fast. Brick data never leaves the GPU: the bake writes the brick buffer and AABB buffer that the acceleration structures are built from, along with a brick count.

**Tight AABBs.** Each brick's bounding box is shrunk down to where the surface actually is, and bricks whose samples all have the same sign (so contain no surface) are deleted. Fewer, tighter boxes means fewer intersection shader invocations per ray.

Brick AABBs (left) vs. Tight AABBs (right)

<img src="img/tight_aabbs_before.png" width="49%"> <img src="img/tight_aabbs_after.png" width="49%">

### Acceleration Structures

The bricks' AABBs become the primitives of a single procedural BLAS, so each brick is one primitive. That BLAS and one BLAS per triangle mesh are instanced in a single TLAS, so SDF bricks and triangle meshes are traced together in the same scene. Both are rebuilt every frame to follow the newly baked bricks.

### Trace

**Ray-surface intersections (Söderlund et al. 2022).** When a ray hits a brick's AABB, the intersection shader walks the voxels the ray passes through using a 3D DDA. Using a voxel's 8 corner samples, we can determine if the ray intersects the surface in that voxel, and where: along the ray, the trilinearly interpolated SDF is a cubic, and its first root inside the voxel is the hit point.

**Solid face test.** When the surface lies exactly on a voxel boundary, floating-point imprecision can cause the root search to miss the hit. If a ray was outside the surface just before entering a voxel, but is inside the surface at the point where it enters, then it crossed the surface exactly at the shared voxel face, and we report a hit there. The test can be toggled from the GUI.

Without the Solid Face Test (left) vs. With (right)

<img src="img/solid_face_off.png" width="49%"> <img src="img/solid_face_on.png" width="49%">

### Surface Properties via CSG

Once a hit is found, the closest-hit shader evaluates the CSG near the hit point to shade it:

- **Albedo** is computed as a blend of the colors of the CSG primitives near the hit.
- **Continuous normals** are computed as the surface gradient using the finite difference method. Normals computed from a voxel's samples alone are only continuous within that voxel, which makes shading look faceted up close; sampling the pruned CSG directly removes those seams.

Normals From Voxel Samples (left) vs. Albedo and Continuous Normals via CSG (right)

<img src="img/normals_discontinuous.png" height="260"> <img src="img/normals_continuous.png" height="260">

## Features

### Animated Scenes

Because the full pruning chain (prune --> bake --> acceleration structures) runs every frame, CSG scenes can change at runtime. The animated scenes (e.g. `scenes/sdf_monument_animated.json`) add a sphere that moves along a path through the scene and is smoothly unioned with the rest of the CSG.

Animated Monument, Pruned and Baked Every Frame

<img src="img/animated_scene.gif">

### Render Modes

There are two render modes, selectable from the GUI:

- **Path Tracer** (slow, realistic): full global illumination with a fixed sample budget per frame, set by the "Samples / pixel" slider. Indirect lighting and soft shadows come for free.
- **Direct Lighting** (fast, less realistic): one primary ray and one shadow ray toward the sun per pixel (SDF scenes are lit by a sun and sky light), with optional **ambient occlusion**, which fakes realistic contact shadows using a fixed number of secondary rays ("AO Samples" slider) within a short radius ("AO Radius" slider).

Path Traced

<img src="img/path_traced.png">

Direct Lighting, AO Disabled (left) vs. AO Enabled (right)

<img src="img/ao_disabled.png" width="49%"> <img src="img/ao_enabled.png" width="49%">

### Debug Views

- **Brick AABB overlay:** a separate rasterization pass draws every brick's bounding box as a wireframe, color coded by height, with sliders to limit rendering along the y axis and isolate individual layers.
- **Debug colors** for all data structures: pruning cell, brick and voxel IDs.

Brick AABB Overlay

<img src="img/debug_brick_overlay.gif">

Brick, Pruning Cell and Voxel ID Debug Views

<img src="img/debug_ids_1.png" width="32%"> <img src="img/debug_ids_2.png" width="32%"> <img src="img/debug_ids_3.png" width="32%">

### GPU Timers

Every stage of the frame is timed on the GPU with timestamp queries and shown in the GUI as a running average: Frame, Prune, Bake, SDF BLAS, TLAS and Trace.

### Sphere Tracer Baseline

For comparison, the renderer can swap its brick intersection shader for a sphere tracer from the Lipschitz Pruning source code (Barbier et al. 2025). The baseline traces the same pruned CSG, but against a single AABB covering the whole domain, so no bricks are baked. It is enabled at compile time by setting `kSphereTraceBaseline` to `true` in `src/vk/pipeline.h`.

## Performance Analysis

All measurements use the animated Monument scene at 1920x1080, in a Release build with validation layers disabled. For each setting, 30 warmup frames are dropped, then each GPU timer is averaged over 300 frames. The animation restarts for each setting and advances by a fixed time step per frame, so every setting renders the same sequence of frames.

- **Ours:** brick intersection shader (Söderlund et al. 2022) on the baked sparse brick set
- **Baseline:** sphere tracer from the Lipschitz Pruning repo (Barbier et al. 2025) on the same pruned CSG

Render modes:
- **Direct Lighting w/ AO:** 1 primary ray + 1 shadow ray + N AO rays per pixel, sweeping N ("AO Samples") from 1 to 16
- **Path Traced:** up to 8 bounces per sample, sweeping samples per pixel from 1 to 16

### Trace Time

<img src="img/perf_trace_direct_ao.png">

<img src="img/perf_trace_path_tracer.png">

| Trace time (ms) | Ours | Baseline | Speedup |
| --- | --- | --- | --- |
| Direct Lighting w/ AO, 1 sample | 0.40 | 2.45 | 6.1x |
| Direct Lighting w/ AO, 16 samples | 1.65 | 12.45 | 7.5x |
| Path Traced, 1 spp | 2.19 | 15.60 | 7.1x |
| Path Traced, 16 spp | 36.64 | 206.47 | 5.6x |

Ours is faster at every setting in both render modes. Both scale linearly with the number of samples, but each additional sample costs far less with bricks: about 0.08 ms vs 0.67 ms per AO sample, and about 2.3 ms vs 12.7 ms per path traced sample. The speedup ratio stays roughly constant (about 6-8x), so the absolute time saved grows with every sample. This is the scaling we hoped HW RT would buy us: the sphere tracer pays for many SDF samples along every ray, while bricks let the RT cores skip empty space and only evaluate the voxels a ray actually passes through.

### Frame Time

<img src="img/perf_frame_direct_ao.png">

<img src="img/perf_frame_path_tracer.png">

Frame time includes the work both versions share every frame, most of all the prune, which takes about 16-20 ms per frame on this scene regardless of render mode or sample count. Ours also pays for the brick bake (about 1.5-1.8 ms) and a larger BLAS build (about 0.3-0.4 ms vs 0.15 ms) that the baseline skips. In the direct lighting mode at low AO sample counts, where tracing is cheap, these costs make the two versions close. As soon as tracing dominates, the faster trace wins out: at 16 spp, a path traced frame takes 58.7 ms with bricks vs 222.6 ms with the baseline.

| Per-frame cost (ms) | Ours | Baseline |
| --- | --- | --- |
| Prune | 16-20 | 16-20 |
| Brick Bake | 1.5-1.8 | 0 |
| SDF BLAS | 0.3-0.4 | 0.15 |
| TLAS | 0.03 | 0.03 |

The prune is now the largest single cost per frame, so it is the first place to look for further optimization (e.g. only re-pruning the parts of the grid that an animated primitive passes through).

## Build Instructions

### Requirements

- Windows with Visual Studio and CMake 3.24+
- A GPU and driver supporting Vulkan 1.3 with `VK_KHR_acceleration_structure` and `VK_KHR_ray_tracing_pipeline`
- The [Vulkan SDK](https://vulkan.lunarg.com/) (tested with 1.4.328). Its installer sets the `VULKAN_SDK` environment variable, which CMake uses to find the Vulkan headers and the `glslc` shader compiler. No other environment variables are needed.

All other dependencies are vendored in `external/` (versions in `external/VERSIONS.md`): volk, vk-bootstrap, Vulkan Memory Allocator, Dear ImGui, GLFW, GLM, nlohmann/json and stb.

### Building and running

    cmake -B build
    cmake --build build --config Release

The scene file is the program's only argument. To change it in Visual Studio, open the project's
**Properties --> Configuration Properties --> Debugging** and edit **Command Arguments** (e.g.
`scenes/sdf_monument_animated.json`). Alternatively, run the executable from the repository root:

    build\bin\Release\cis565_path_tracer.exe scenes\sdf_monument_animated.json

### Scenes

SDF scenes add an `SDF` block to the scene file, pointing at a CSG tree in `scenes/csg/`:

    "SDF":
    {
        "CSG": "csg/monument.json",
        "BRICKS": "monument.bricks",
        "MATERIAL": "sdf_white",
        "ANIMATE": true
    }

`ANIMATE` adds the moving sphere to the CSG. Without a `CSG` entry, prebaked bricks are loaded from the `.bricks` file instead, and no pruning or baking runs.

Included SDF scenes: `sdf_monument.json`, `sdf_monument_animated.json`, `sdf_test_anim.json`, `sdf_test_union_smooth.json`, `sdf_test_union_hard.json`, `sdf_test_inter.json` and `sdf_test_sub.json`.

### Controls

- **Left mouse:** orbit
- **Right mouse:** pan
- **Middle mouse:** move along the ground plane
- **Scroll:** zoom
- **Space:** re-center the camera
- **S:** toggle the GUI

## References

### Papers

Barbier, W., et al. 2025. Lipschitz Pruning: Hierarchical Simplification of Primitive-Based SDFs. [Link](https://wbrbr.org/publications/LipschitzPruning/)

Hansson Söderlund, H., Evans, A., Akenine-Möller, T. 2022. Ray Tracing of Signed Distance Function Grids. *Journal of Computer Graphics Techniques*. [Link](https://research.nvidia.com/publication/2022-09_ray-tracing-signed-distance-function-grids)

Hansson-Söderlund, H., Akenine-Möller, T. 2023. Tight Bounding Boxes for Voxels and Bricks in a Signed Distance Field Ray Tracer. [Link](https://research.nvidia.com/publication/2023-05_tight-bounding-boxes-voxels-and-bricks-signed-distance-field-ray-tracer)

### Source Code

Lipschitz Pruning source code (pruning compute shaders, CSG evaluation and the sphere tracer baseline). [Link](https://github.com/wbrbr/LipschitzPruning)

### Images

Complex SDF scene ("Snail") by Inigo Quilez. [Link](https://www.shadertoy.com/view/ld3Gz2)

CSG tree diagram. [Link](https://en.wikipedia.org/wiki/Constructive_solid_geometry)

Sphere tracing diagram. [Link](https://www.researchgate.net/figure/The-sphere-tracing-algorithm-takes-distance-sized-steps-along-the-ray-These-distance_fig1_348518012)

Pruned CSG tree figure from Barbier et al. 2025, voxel sample figure from Hansson Söderlund et al. 2022.

### Other CIS Courses

#### CIS 5610 Advanced Rendering

bsdf.glsl, math.glsl, raygen.rgen, sampleWarping.glsl - BSDF, sampling, and integrator logic adapted from *HW7: Global Illumination*
