# Source of the ROKAE AR5 model files

**Origin:** ROKAE `rokae_description` ROS 2 package, version 0.0.5. Its package.xml says:
- maintainer: `wang <wangyifan@rokae.com>`
- license: Apache License 2.0
- description: "Version 0.0.5 adds AR3L/AR3R/AR5L08/AR5R08 ..."

**Where it was obtained:** this is not a manufacturer-hosted download. The files come from a public third-party mirror,
https://github.com/Airomantic/ar3_ws, path `src/rokae_ros2-v0.0.5/rokae_description/`, commit `49a02dbf4af2412612d2b2d6af9704d47efb4322`
(fetched 2026-11-20). The TsinghuaC3I/HandsOn benchmark (MIT) found the same mirror independently. Its NOTICE says the
AR5-5_08 meshes there are byte-identical to the ones it uses. I checked that its copy of
`AR5-5_08R-W4C1C5.urdf.xacro` is identical to the one in this folder.

**What was copied, unmodified:**
- `upstream/AR5-5_0{7,8}{L,R}-*.urdf.xacro`, `AR5-5_07*.ros2_control.xacro`, `package.xml`
- `upstream/LICENSE-Apache-2.0`: the full Apache-2.0 text, taken from HandsOn's copy, because the mirror has no license file
- `meshes/AR5-5_08{L,R}-W4C1C5/visual/*.stl` and `meshes/AR5-5_07{L,R}-W4C4A2/visual/*.stl`. Units are mm; the MJCF scales them by 0.001.
  The upstream `collision/` STLs for 08 are byte-identical to `visual/`, so they were not copied.
- Checksums: `SHA256SUMS`

**Which variant matches the datasheet:**

| model code | shoulder→elbow | elbow→wrist | wrist→flange | total | matches |
|---|---|---|---|---|---|
| AR5-5_08{L,R}-W4C1C5 | 0.332 | 0.278 | 0.090 | **0.700 m** | brochure (2026-09-24) "Operating radius 700 mm" |
| AR5-5_07{L,R}-W4C4A2 | 0.314 | 0.272 | 0.097 | **0.683 m** | product web page "Operating radius 683 mm" |

The same check on the AR3 gives AR3-3_07: 0.281 + 0.276 + 0.093 = 0.650 m, which equals the AR3 datasheet figure of 650 mm.

**Known issues in the upstream data:**
- The inertials in the AR5-5_07 files are the same as in AR5-5_08 (identical masses, shorter links), so they were probably reused.
- The link masses add up to 10.669 kg (links 1-7; the base has no inertial). The datasheet weight is 10 kg.
- Joint 6/7 ranges: the 08 URDF has ±50° and the 07 URDF has ±60°, but the datasheet says ±60° / ±90°.
  The public CCS V2 description (fiveages-sim, which has a real-hardware driver) uses ±0.85 rad (±48.7°) for 08-geometry arms.
- The effort limits 108/108/66/66/19/19/19 N·m and the velocity limits 175/175/270/300/240/240/240 °/s come from the URDF only.
  ROKAE publishes neither per-joint torque nor per-joint speed for the AR5.
