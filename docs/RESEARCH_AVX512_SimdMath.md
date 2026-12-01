# Deep Research: Best Practices for AVX-512 / 16-Wide SIMD in a Game-Dev Math Library

**Status:** research synthesis (Dec 2026). Compiled from Intel/AMD architecture documentation and teardowns,
HPG/SIGGRAPH/TOMS/arXiv papers, production engine sources (DirectXMath, Jolt, Embree, Frostbite-era SPU work),
Rust ecosystem surveys, and long-form engineering blogs. All claims marked 📖 are sourced; numbers marked ⚠️ are
hardware-specific and must be re-measured on your target machine.

---

## 0. The one-paragraph answer

AVX-512's 16-wide registers are almost never useful for *one* vector, *one* quaternion, or *one* 4x4 matrix —
those are 4-wide (or 3-wide + waste) problems that hit latency, not throughput. The correct use of a game-dev
math library at 16-wide is **horizontal SIMD over a batch of independent objects of the same type**, with data
laid out SoA (one `f32x16` per component), driven by masked loops, and reached through a thin dispatch layer
that also provides SSE/AVX2/NEON fallbacks. Concretely: keep scalar `Vec3`/`Quat`/`Mat44` for authoring, IO and
single-object math; add `Vec3x16`/`Quatx16`/`F32x16` SoA containers; put the *algorithms* (integrate, cull,
transform, skinning) in per-ISA kernels behind a runtime dispatcher; never make a 16-wide register the currency
of your API.

---

## 1. Hardware reality (📖 verified, 2026)

| CPU class | 512-bit execution | Throughput | Notes |
|---|---|---|---|
| Intel Skylake-X / Cascade Lake | 2 × 512-bit FP | 1024 bits/cycle | Severe license-based downclock; **~50,000-cycle transition** from scalar→512-bit where the wide unit runs degraded. All-core AVX-512 often *slower* than AVX2. 📖 numberworld.org Zen4/Zen5 teardowns (citing Agner Fog) |
| Intel Ice Lake / Tiger Lake / Sapphire Rapids | 2 × 512-bit FP | 1024 bits/cycle | Downclocking mostly fixed; profitable overall 📖 Shnatsel 2026, lemire.me |
| Intel Alder/Raptor/Lunar Lake (client) | **none** | 3 × 256-bit | AVX-512 disabled/removed from consumer Intel since 2021 📖 |
| AMD Zen 4 | double-pumped onto 256-bit HW | 1024 bits/cycle | Competitive anyway; no artificial AVX offsets 📖 |
| AMD Zen 5 (Granite Ridge/desktop+server) | **4 × 512-bit, native** | **2048 bits/cycle** | 2×512-bit load + 1×512-bit store per cycle; thermal-only throttling; no transition penalty 📖 |
| AMD Zen 5c / Strix Point (mobile) | 256-bit datapaths | 1024 bits/cycle | Full ISA, half throughput |
| PS5 / Xbox Series (Zen 2) | **no AVX-512** | AVX2 max | Console targets cap you at AVX2 for the foreseeable future |
| ARM (Switch 1/2, mobile) | NEON 128-bit | 4-wide f32 | SVE2 exists but ships at 128-bit 📖 Shnatsel |

Additional hard facts that shape library design:

- **AVX-512 = 32 zmm registers + 8 mask (k) registers.** Double the register file of AVX2, which is the single
  biggest architectural win: you can keep 16-wide data for many objects resident without spilling.
- **Masks are first-class.** `vcmpps`→k, `vpblendmd`, masked loads/stores, `vpcompressd` (stream compaction).
  This is the correct replacement for per-lane branching.
- **Gather/scatter are slow.** `vgatherdps zmm` ≈ 26-cycle latency, ~1 per 5 cycles throughput on Ice Lake 📖
  uops.info; worse on AMD (decoded to many µops; 4× slowdowns when the compiler emits them 📖 LLVM #70259/#91370).
  Design data layouts so you never need them.
- **Memory bandwidth kills wide SIMD.** Alexander Yee's Zen 5 measurement: a 9950X at DDR5-4800 must issue
  **~340 AVX-512 instructions per 512-bit load** just to stay off the memory-bottleneck cliff. Any game
  workload that streams positions every frame will be bandwidth-bound long before it is ALU-bound.
- **Downclocking only matters on pre-Ice-Lake Intel**; on AMD it is thermal and fine-grained, so "sprinkling"
  512-bit ops into scalar code is free there (📖 Zen5 teardown: "no penalty for using AVX512 on Zen5").
- **Market share: ~24% of Steam systems have AVX-512 (2026)** 📖 Shnatsel; ~15% of Firefox hardware survey
  systems lack even AVX2. So AVX-512 is a *runtime-detected bonus tier*, not a baseline.

### Consequence for your library
Write three tiers: scalar (always), SSE/AVX2 (baseline x86, NEON baseline on ARM), AVX-512 (detected, and
gated to Ice Lake+/AMD — the early "has AVX-512 but hurts" parts should take the AVX2 path). Rust's
`fearless_simd` and `archmage` implement exactly this gating already 📖.

---

## 2. The fundamental decision: horizontal vs. vertical SIMD

📖 vkguide "Intro to practical SIMD for graphics" frames this crisply:

- **Vertical SIMD** — use SIMD to do *one* operation faster (a 4x4 matmul: 4 dot products per row, or 4
  broadcasts + FMA chains). Best for single-object math. Ceiling is ~2× for small matrices because the work
  is already wide and you add shuffle/broadcast/latency overhead.
- **Horizontal SIMD** — use SIMD to do the *same* operation on N objects (8 spheres' frustum cull, 16
  particles' integration). Ceiling is ~N× minus load/store and pack/unpack.

16-wide registers are a **horizontal** tool. A single `Vec4` is 128-bit; a `Mat44` is 4×128-bit; a `Quat` is
128-bit. The only things in a game that are naturally 512-bit are *sets* of them.

The corollary that most libraries get wrong: `class Vec3 { __m128 xyz; }` buys you almost nothing (you pay
for the 4th lane you never use, and every non-inlined call boundary round-trips through memory — see §4).

---

## 3. Data layout: SoA, AoSoA, or padded-AoS?

### 3.1 The options

| Layout | Example | Use it when |
|---|---|---|
| AoS (array of struct) | `Vec3 pos[N]` | authoring, GPU upload, random single-object access, small N |
| **AoS + padding** | `Vec4 pos[N]` (16B aligned) | one-object-at-a-time vector math: a whole `Vec3` lands in one 128-bit load/store |
| **SoA** | `f32 px[N], py[N], pz[N]` | horizontal kernels, transforms, culling, physics integration |
| **AoSoA** | `{ f32 px[16], py[16], pz[16]; } blocks[N/16]` | the production sweet spot: contiguous 64-byte streams, no split cache lines, cache-line-blocked |

### 3.2 The counter-evidence (important, and usually mis-cited)

📖 Watanabe et al., *"SIMD Vectorization for the Lennard-Jones Potential with AVX2 and AVX-512"*
(arXiv:1806.05713), on Haswell / Knights Landing / Skylake:

- With **AVX2** (i.e. gather-based indirect access), **AoS-with-padding beat SoA** (+51% vs scalar on Haswell,
  +44% on Skylake for the LJ kernel), because each struct fits in one aligned 256-bit load.
- With **AVX-512** the AoS/SoA gap became *minor*; the winner depended on which optimizations you combined.
- Where AVX-512 genuinely won was **masks**: replacing the scalar remainder loop with a masked tail
  (`_mm512_cmp_epi64_mask` loop counter mask) was **+18%**; eliminating the compiler's `vpconflictd`
  scatter-conflict detection was **+7%**; software-pipelining the load/compute/store phases added more IPC.

Take-away for a math library: **SoA is right for batch kernels; padded-AoS is right for single-object SIMD;
the win from AVX-512 often comes from masking the tail, not from the width.** Always benchmark both — this is
the single most-quoted mistake in the literature.

### 3.3 Cache-line geometry

- 64-byte cache line = 16 f32 = exactly one `f32x16`. Size your AoSoA blocks so that each component stream is
  a whole number of cache lines (16 floats, or 8 doubles).
- 📖 Watanabe et al. also show "AoS8" (one atom = 3 pos + 3 vel + 2 pad = 64B line) beating SoA *with
  software pipelining*, i.e. layout and scheduling interact. There is no universal winner — measure.
- 📖 Embree (Wald et al., JCGT 2014 / HPG 2016) goes the other way deliberately: ray *packets* of 4–16 rays in
  **SoA**, exploiting *ray coherence*. For games: BVH traversal, particle systems, point-light loops,
  SIMD rasterization (tiles of 32×8 chosen for AVX2 8-wide 📖 HPG'16) — all SoA-packet designs.

---

## 4. Type-by-type design

### 4.1 Scalars and Vec3
- Keep `f32`. Beware **denormals**: 📖 Shnatsel 2026 documents a **30× Intel slowdown / 2× AMD** for FP values
  near zero. Provide an FTZ/DAZ flag (`_mm_setcsr` / `_MM_FLUSH_ZERO_ON`) for game-tuned kernels, and validate
  it doesn't break your physics.
- `Vec3` stays 3 floats in the API (12B, GPU-friendly). Do **not** wrap `__m128` for it in the public type —
  see §7.

### 4.2 Vec4 / Vec3x16 (horizontal)
SoA containers: `Vec3x16 { x: F32x16, y: F32x16, z: F32x16 }`.
Add/sub/mul-by-scalar/add-blend are 1:1 with registers. Reductions (dot, length) are a horizontal sum —
implement with `_mm512_reduce_add_ps` (AVX-512 has `_mm512_reduce_add_ps`, a big ergonomic win over AVX2) or
manual tree, and offer a deterministic (fixed tree) variant.

### 4.3 Matrix (4x4)
- **Column-major, "basis vectors"**: store as 4 × `Vec4`, so each is one 128-bit load. This is what
  DirectXMath's `XMMATRIX` and vkguide's matmul assume.
- **Single-matrix ops (vertical SIMD)**: `A*B` = per output column, broadcast elements of B's rows and FMA
  against A's 4 basis vectors. With AVX-512 use `_mm512_broadcast_ss` instead of shuffles — 📖 vkguide shows
  the compiler already rewrites shuffles into broadcasts, and the AVX2 version is ~2× the scalar version,
  with FMA adding another ~20%.
- **Batch transform of 16 vertices (horizontal) — the money case**: keep vertices SoA (`vx[16], vy[16], vz[16]`
  = 3 zmm), then
  `out_x = fmadd(bcast(m00), vx, m03)` chain → 12 FMAs per 16 vertices for an affine 4x4. Same for skinning
  (weighted blend of bone matrices), point-cloud transforms, and instancing.
- **Skinnning/LBS**: pre-multiply bone palette per instance into SoA and do "16 vertices × K bones" as a
  stream of 16-wide FMAs; 📖 SIGGRAPH skinning courses confirm LBS is transform+blend, i.e. ideal for this.

### 4.4 Quaternions (their correct name: Hamilton product, unit quaternions / versors)
📖 Williams-Young & Li (TOMS, arXiv:1903.05575): quaternion multiply is 16 real FLOPs and beats the
isomorphic 2×2 complex representation (32) and 4x4 matrix equivalents by ~2–4×; quaternion storage is 16B vs
64B. Practical consequence: **store rotations as quaternions, not matrices**, and batch them SoA.
- Batch layout: `Quatx16 { x, y, z, w: [F32x16; 4] }`.
- Hamilton product of 16 quats at once: 4 registers each for a/b; each output component is a 4-term signed
  FMA sum — ~16 FMAs for 16 quaternion products. Use `_mm512_fnmadd_ps`/blend for the sign pattern (the
  cross-product part) rather than branching.
- `rotate_vec` (the hot op): `t = 2*cross(q.xyz, v); v' = v + q.w*t + cross(q.xyz, t)` → 2 "cross products",
  each 2 FMA + 1 sub, all 16-wide. ~9 vector ops for 16 rotated vectors.
- `normalize`: multiply by `_mm512_rsqrt14_ps(len2)` refined with one Newton step, or use
  `_mm512_rcp14_ps` + second-order correction. 📖 Watanabe et al. flag `vrcp14/vrcp28` + NR as the "next
  win" for AVX-512 on Skylake.
- **Never** `q.to_matrix()` inside a hot loop — that's a 4x4 AoS construction from SoA data, the worst case for
  both shuffles and bandwidth. Provide `Mat44x4` (4 matrices at once, i.e. 16-wide per column) for the rare
  "I really need 16 matrices" case, and prefer quats everywhere else.

### 4.5 Planes, rays, spheres, AABBs, frusta
- Frustum culling: keep the 6 planes as 6 × `Vec4` (vertical), cull 16 spheres at once (horizontal).
  📖 vkguide's AVX2 version shows the branchless compare→`movemask` pattern; with AVX-512 you get a 16-bit
  `_mm512_movepi8_mask`/`_mm512_cmpps` mask and can use it for **stream compaction** (`vpcompressd`) instead
  of a bitfield + scalar loop — a genuine AVX-512-only capability.
- Ray/AABB: SoA origins+directions, prepacked inverse-directions and sign masks; 16 rays per packet
  (📖 Embree's packet model, adapted).

### 4.6 Animation data (quantization)
- Quaternion tracks: 3 × 16-bit components + dropped w (reconstruct as `sqrt(1-|xyz|²)`), shortest-arc fix.
  📖 Unreal's animation codec reference documents exactly this; the Bitsquid/Initiative blog plus
  "Quant"-derived libraries do ~32-bit quats.
- Normals: octahedral or 11-11-10; convert 16 at once with `_mm512_cvtps_ph` (AVX512-F) / back with
  `_mm512_cvtepi32_ps`+shift. Halves memory traffic — which, per §1, is the actual bottleneck.
- This is where 16-wide pays twice: half the bytes *and* 16-lane convert ops.

---

## 5. Kernel-level techniques that actually matter

1. **FMA everywhere** (3-operand, free rounding difference, higher precision). ~2× on dot-product-heavy code.
2. **Break dependency chains.** 📖 ryg (fgiesen) "A whirlwind introduction to dataflow graphs": throughput is
   `min(port limit, longest-latency-chain)`. A single-accumulator dot-product loop is latency-bound
   (FMA latency ≈ 4 cycles Intel / 3 on Zen 5 📖). Use 4–8 independent accumulators; that's the same insight
   as Watanabe's software pipelining (+IPC) and the HPC "multiple accumulators" rule.
   On Zen 5 you now need **8-way ILP minimum** even for formerly-1-cycle ops (latency regressed to 2 cycles
   while width doubled to 4×512-bit) 📖.
3. **Masks instead of branches.** Tail loops, divergent per-lane predicates, culling partials. AVX-512
   `k`-registers are strictly better than AVX2 blends; masked loads/stores also kill the need for a scalar
   remainder loop entirely (📖 +18% in the LJ study).
4. **Avoid gather/scatter.** Pre-shuffle/repack data into SoA once (a "pack" phase), consume it, then unpack.
   The pack/unpack cost is amortized over many ops on the same object — this is why `pack_*`/`unpack_*`
   helpers exist in 📖 David-OConnor/lin-alg (the closest prior art to what you're building: `Vec3x8`,
   `Quatx8`, f32x8, explicit `pack_vec3x16` with last-chunk lane counts).
5. **Transpose with 2-operand shuffles.** AoS→SoA and SoA→AOS for 16-wide (4×4 or 8×8 tiles) is the classic
   `unpacklo/hi`+`permute2f128`/`vpermt2ps` tree. AVX-512's `vpermt2ps`/VBMI `vpermb` make 512-bit shuffles
   much cheaper than AVX2 (📖 Zen 5 does 2×512-bit byte-granular shuffles/cycle, 4× Intel's best).
6. **Use broadcasts from memory** (`vbroadcastss`), not `set1`, and load scalars straight into a lane —
   avoids a GPR round trip.
7. **Don't fight the compiler on the easy cases.** 📖 vkguide benchmark: for a plain array add, autovectorized
   C **beat** hand-written SSE/AVX intrinsics. Hand-vectorize only where the dataflow proves it
   (matmul, culls, physics kernels) — and verify with Godbolt + counters.
8. **Software pipelining** of load→compute→store stages (📖 Watanabe +55% IPC on Haswell for one kernel).
9. **Alignment and huge pages**: 64-byte align all batch buffers; use aligned loads in steady-state loops and
   unaligned only at the head/tail.

---

## 6. Where 16-wide *loses* (design guardrails)

- One-object math (a single `Quat*Quat`, a camera view-proj). Use 4-wide vertical SIMD, or even scalar.
- Anything where the "16" objects are actually different types or have divergent branches. Keep a scalar path.
- Memory-bound kernels (see the ~340-instr-per-load figure). Then the win comes from **quantization and
  layout**, not from width.
- Gather/scatter-heavy code paths. Restructure data instead.
- Small-N loops: the tail mask cost and dispatch overhead dominate; require `N >= 4·LANES` before using the
  wide kernel, else fall through to the 4-wide/scalar kernel.
- Function boundaries: in both SysV AMD64 and Windows x64, `__m512`-class types are **passed in memory**,
  not registers. Kernel APIs must take slices/pointers and loop internally; never return `F32x16` by value
  from a `#[noinline]` boundary.

---

## 7. API design / encapsulation lessons (production-tested)

- 📖 **DirectXMath**: `XMVECTOR` is *defined* as 4-wide; the whole library, calling convention, and docs are
  built around "stay in registers, don't dip to scalar". Its own optimization guide warns that mixing scalar
  and vector code (and the load/store traffic around it) is where the gains die.
- 📖 **All8Up's "Practical Cross Platform SIMD Math" (gamedev.net)**: a full 4x4 SIMD math class in a ray
  tracer gave only **+15% (SSE) to +26% (SSE4)** vs scalar C++ — and the naive reference SIMD version was
  *12% slower* than scalar. Passing the wrapper class by const-reference instead of by the underlying register
  type cost 4%; fixing it recovered it. Lesson: **the abstraction layer is the tax**, not the SIMD.
- 📖 **Jolt Physics**: `Vec4`/`Quat`/`Mat44` are thin 4-wide SIMD wrappers with explicit aligned load/store
  helpers (`sLoadFloat4Aligned`), FMA helpers, and SSE2/SSE4/NEON backends with `JPH_USE_*` compile-time
  selection — i.e. a "4-wide only" library that gets its wins from layout + ILP, and never pretends one matrix
  is a 512-bit problem.
- 📖 **lin-alg (Rust)**: SoA `Vec3x8`/`Quatx8`/`f32x8` types mimicking `core::simd`, plus `pack`/`unpack`
  utilities that handle the last partial chunk. Explicitly documents itself as "the opposite of glam/cgmath's
  AoS approach". This is the exact API shape I recommend for your `Vec3x16`.
- **Recommended hybrid (and what Frostbite/Embree-style production code converges on):**
  1. Scalar types (`Vec3`, `Quat`, `Mat44`) — AoS, 16B aligned, trivially serializable, GPU-uploadable.
  2. `F32x4`/`Vec4`/`Quat` vertical ops for single-object math (shared with the scalar types by conversion).
  3. `Vec3x16`, `Quatx16`, `F32x16`, `Mat44x4` horizontal containers **plus pack/unpack** at the boundary.
  4. Algorithm-level kernels (`transform_positions`, `integrate_velocities`, `cull_spheres`,
     `build_skinning_matrices`) that take `&[Vec3]`/SoA slices and are the *only* place that knows about ISA.
  5. Runtime dispatch + scalar fallback + AVX2 fallback.

---

## 8. Rust-specific toolchain facts (since this repo is Rust)

- **AVX-512 intrinsics are stable**: `core::arch::x86` AVX-512 (`avx512f`, `bw`, `dq`, `vl`, `vbmi`, …)
  stabilized in **Rust 1.89**; AVX512-FP16 in **1.94** 📖.
- Safe intrinsics: `#[target_feature(enable = "...")]` functions can call intrinsics **without `unsafe`**
  since 1.87 📖; combine with a CPU-feature token (`archmage::#[arcane]`, `fearless_simd::#[simd]`,
  `safe_unaligned_simd`) for safe dispatch.
- **Library choice (📖 Shnatsel, "State of SIMD in Rust 2026")**:
  - `fearless_simd` — all-in-one, safe, multiversioning that "just works" even for tiny functions, and
    **gates AVX-512 to Ice Lake+ and AMD**. Best default.
  - `archmage` — tokens + `safe_unaligned_simd`; also has the Ice-Lake-vs-early-AVX512 split.
  - `wide` — `f32x16` exists, but fundamentally incompatible with multiversioning (only usable if you build
    with `-C target-cpu=` for known hardware).
  - `std::simd` — nightly-only, building-block quality (bad `reduce_sum`, no trig).
  - `pulp` / `macerator` — native-width oriented, needed if you want exotic per-feature intrinsics.
  - `multiversion` crate — annotate a function; dispatch overhead is a dozen instructions, so only put it on
    *functions with loops*.
- Known Rust/LLVM landmines to guard your tests against: LLVM sometimes emits gather/scatter when
  autovectorizing with `-C target-cpu=`, costing **1.75× on Intel, 4× on AMD** 📖; 512-bit constant shuffles
  had a catastrophic lowering bug (LLVM, fixed in 23) 📖.
- Practical build matrix: `-C target-cpu=x86-64-v2` baseline-ish, `v3` for AVX2, `v4` for AVX-512 — but for a
  distributed library use multiversioning, not a fixed `target-cpu`.

---

## 9. Validation methodology (do this, or you will ship the wrong layout)

1. **Golden tests**: every wide kernel must have a scalar reference and a bit-exact (or N-ULP) comparison
   across random inputs, including NaNs/Infs (📖 All8Up's `v*0 == 0` trick for NaN/Inf detection).
2. **Microbenchmarks** with `std::hint::black_box`, `core::arch::x86_64::_rdtsc`, MOE < 1%; sweep N
   (16, 64, 1k, 1M) because the compute/bandwidth crossover is the real decision point.
3. **Roofline**: plot achieved `flops/cycle` vs arithmetic intensity; on Zen 5 the memory wall is at
   ~340 AVX-512 instrs per 512-bit load. If you're below it, widen; if above it, stop and reduce bytes.
4. **Perf counters** (`perf stat -e cycles,instructions,fp_arith_inst_retired.512b_packed_single`,
   `uops_dispatched_port_*`) to confirm you're actually issuing 512-bit µops and which port saturates.
5. **Godbolt** every hand-vectorized kernel and diff against the compiler's autovectorized version.
6. Test on: an AVX2-only machine, an AMD Zen 4/5, an Ice Lake/Tiger Lake, and (if available) a Skylake-X —
   the optimal layout differs between them 📖 (Watanabe: "trial and error are necessary").

---

## 10. Key sources

**Hardware / performance**
- A. Yee (Mysticial), *Zen5's AVX512 Teardown* — https://numberworld.org/blogs/2024_8_7_zen5_avx512_teardown/
  and the Zen4 edition (Mersenne Forum, archived). Includes instlat dumps for Zen 5 desktop/Strix Point.
- Chips and Cheese, *Zen 5's AVX-512 Frequency Behavior* (2025).
- D. Lemire, *"AVX-512: when and how to use these new instructions"* (2018); *"The dangers of AVX-512
  throttling"* (2018).
- Intel, *AVX-512 Permuting Data Within and Between AVX Registers* tech guide (PDF).
- uops.info instruction latency/throughput tables (`vgatherdps zmm` ≈ 26c latency, ~5c throughput on ICL).

**Papers**
- I. Wald et al., *"Embree: A Kernel Framework for Efficient CPU Ray Tracing"* (HPG 2014) and
  *"Efficient Ray Tracing Kernels for Modern CPU Architectures"* (JCGT 4(4), 2015) — SoA packets, ray
  coherence, 16-wide.
- Wald et al., *"Local Shading Coherence Extraction for SIMD-Efficient Path Tracing"* (HPG 2016) — AoS vs
  SoA packets for shading; the tile-size/SIMD-width trade-off.
- H. Watanabe, K. Nakagawa, *"SIMD Vectorization for the Lennard-Jones Potential with AVX2 and AVX-512"*
  arXiv:1806.05713 — AoS-padded vs SoA, masked remainder loops, conflict detection, software pipelining.
- D. B. Williams-Young, X. Li, *"On the Efficacy and High-Performance Implementation of Quaternion Matrix
  Multiplication"* (TOMS; arXiv:1903.05575) — quaternion FLOP counts, GEMM micro-kernel strategy.
- HPG 2016 SIMD CPU rasterization paper (tile 32×8 chosen for AVX2 8-wide).

**Engineering practice**
- Microsoft, *DirectXMath* docs: "Library Internals" (calling conventions), "Code Optimization with the
  DirectXMath Library".
- vkguide.dev, *"Intro to practical SIMD for graphics"* — vertical vs horizontal, benchmarks, AoS→SoA
  SpherePack, FMA.
- All8Up, *"Practical Cross Platform SIMD Math"* + Part 2 (gamedev.net) — abstraction-layer tax, pass-by-
  register.
- ryg (Fabian Giesen), *"A whirlwind introduction to dataflow graphs"* — latency chains, ILP, unrolling,
  critical path.
- Mike Acton, *"Data-Oriented Design and C++"* (CppCon 2014) — the why behind all of this.
- Jolt Physics source (`Jolt/Math/*.inl`) — production 4-wide math layer.
- David-OConnor/lin-alg (Rust crate) — SoA `Vec3x8`/`Quatx8`/`f32x8` + pack/unpack, the closest prior art.
- S. Davidoff, *"The state of SIMD in Rust in 2026"* — crate landscape, AVX-512 gating, compiler bug list.
- Unity Burst docs — AVX-512 disallowed at runtime (falls back), relevant if you compare to DOTS.
- Intel SPMD Program Compiler (ISPC) — if you ever want to write kernels as SPMD instead of intrinsics.