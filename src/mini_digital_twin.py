"""
Mini Digital Twin — two scans of the same scene → aligned, merged, meshed, compared.

Pipeline: load → preprocess → global registration (FPFH + RANSAC)
          → ICP refinement → merge → Poisson mesh → change map

Why two registration steps? ICP only finds the *nearest* good alignment.
Started from a bad pose it locks into a wrong one. The global step finds a
rough pose from shape features first; ICP then makes it precise.

Run:
  python src/mini_digital_twin.py                        demo with data/elephant.ply
  python src/mini_digital_twin.py --skip-global          experiment: ICP alone, from a bad start
  python src/mini_digital_twin.py --a before.ply --b after.ply     your own two scans
  python src/mini_digital_twin.py --voxel 0.1            coarser grid, fewer points
  python src/mini_digital_twin.py --no-view              no 3D windows, only numbers and files

Each 3D window shows one step. Close it to continue. The merged cloud, the
mesh and the change map are saved to output/.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import open3d as o3d

from common import DATA_DIR, output_path

# =========================
# EDIT PATHS HERE
# =========================
A_PATH = DATA_DIR / "elephant.ply"   # first scan ("before")
B_PATH = None                        # second scan ("after"), e.g. DATA_DIR / "my_scan_2.ply"
# B_PATH = None → demo mode: B is a moved and slightly changed copy of A,
# so you can see registration and the change map work with one file.

# =========================
# PARAMETERS (safe defaults)
# =========================
VOXEL = 0.03
NB_NEIGHBORS = 20
STD_RATIO = 2.0

NORMAL_RADIUS = 0.10      # rule of thumb: 2–4 * VOXEL
NORMAL_MAX_NN = 30

ICP_MAX_CORR = 0.08       # increase (0.10–0.15) if ICP fails
POISSON_DEPTH = 9
DENSITY_Q = 0.02          # remove bottom 2% density vertices
CHANGE_THRESH = 0.03      # meters, e.g. 0.02–0.05

FPFH_RADIUS = VOXEL * 5   # feature radius for global registration
RANSAC_DIST = VOXEL * 1.5


def load_pcd(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if pcd.is_empty():
        raise ValueError(f"Empty point cloud: {path}")
    return pcd


def preprocess(
    pcd: o3d.geometry.PointCloud,
    voxel: float,
    nb_neighbors: int,
    std_ratio: float,
    normal_radius: float,
    normal_max_nn: int,
) -> o3d.geometry.PointCloud:
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius, max_nn=normal_max_nn
        )
    )
    # makes normals more consistent (optional but helps Poisson)
    pcd.orient_normals_consistent_tangent_plane(30)
    return pcd


def make_demo_scan(a: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Simulated second scan: A rotated + shifted, with one region pushed outward."""
    b = copy.deepcopy(a)
    pts = np.asarray(b.points)
    center = pts.mean(axis=0)
    extent = pts.max(axis=0) - pts.min(axis=0)

    # local change: bump the points near one corner by 10% of the object size
    corner = pts.min(axis=0) + extent * 0.25
    near = np.linalg.norm(pts - corner, axis=1) < extent.max() * 0.15
    pts[near] += extent.max() * 0.10 * np.array([0.0, 0.0, 1.0])
    b.points = o3d.utility.Vector3dVector(pts)

    # different scanner pose
    R = b.get_rotation_matrix_from_xyz((0.3, -0.5, 0.8))
    b.rotate(R, center=center)
    b.translate(extent * np.array([0.4, -0.2, 0.1]))
    return b


def fpfh(pcd: o3d.geometry.PointCloud):
    """Fast Point Feature Histograms: a local shape descriptor per point."""
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=FPFH_RADIUS, max_nn=100)
    )


def global_register(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> o3d.pipelines.registration.RegistrationResult:
    """Rough alignment from feature matches, robust to any starting pose."""
    reg = o3d.pipelines.registration
    return reg.registration_ransac_based_on_feature_matching(
        source, target, fpfh(source), fpfh(target),
        mutual_filter=True,
        max_correspondence_distance=RANSAC_DIST,
        estimation_method=reg.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            reg.CorrespondenceCheckerBasedOnDistance(RANSAC_DIST),
        ],
        criteria=reg.RANSACConvergenceCriteria(100000, 0.999),
    )


def icp_register(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_corr: float,
    init: np.ndarray,
) -> o3d.pipelines.registration.RegistrationResult:
    """Precise alignment, starting from the global result."""
    result = o3d.pipelines.registration.registration_icp(
        source, target, max_corr, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )
    return result


def poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    depth: int,
    density_quantile: float,
) -> o3d.geometry.TriangleMesh:
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)

    # simple cleanup: remove low-density vertices (floating junk)
    cutoff = np.quantile(densities, density_quantile)
    vertices_to_remove = densities < cutoff
    mesh.remove_vertices_by_mask(vertices_to_remove)

    mesh.compute_vertex_normals()
    return mesh


def change_map(
    a: o3d.geometry.PointCloud,
    b_aligned: o3d.geometry.PointCloud,
    threshold: float,
) -> o3d.geometry.PointCloud:
    d = np.asarray(a.compute_point_cloud_distance(b_aligned))
    colored = o3d.geometry.PointCloud(a)

    colors = np.zeros((len(d), 3), dtype=np.float64)
    changed = d > threshold

    # unchanged = gray, changed = red
    colors[~changed] = [0.6, 0.6, 0.6]
    colors[changed] = [1.0, 0.2, 0.2]

    colored.colors = o3d.utility.Vector3dVector(colors)
    return colored


def parse_args():
    ap = argparse.ArgumentParser(description="Two scans of one scene: align, merge, mesh, compare.")
    ap.add_argument("--a", type=Path, default=A_PATH, help="first scan (default: data/elephant.ply)")
    ap.add_argument("--b", type=Path, default=B_PATH, help="second scan (default: a moved, changed copy of the first)")
    ap.add_argument("--voxel", type=float, default=VOXEL, help=f"grid cell size for downsampling (default {VOXEL})")
    ap.add_argument("--skip-global", action="store_true", help="experiment: start ICP from the raw pose")
    ap.add_argument("--no-view", action="store_true", help="do not open 3D windows")
    return ap.parse_args()


def main():
    global VOXEL, NORMAL_RADIUS, ICP_MAX_CORR, CHANGE_THRESH, FPFH_RADIUS, RANSAC_DIST
    args = parse_args()
    if args.voxel != VOXEL:
        # every distance in the pipeline is a multiple of the cell size
        k = args.voxel / VOXEL
        VOXEL, NORMAL_RADIUS, ICP_MAX_CORR = args.voxel, NORMAL_RADIUS * k, ICP_MAX_CORR * k
        CHANGE_THRESH, FPFH_RADIUS, RANSAC_DIST = CHANGE_THRESH * k, FPFH_RADIUS * k, RANSAC_DIST * k

    def view(geometries):
        if not args.no_view:
            o3d.visualization.draw_geometries(geometries)

    # 1) Load
    A_raw = load_pcd(str(args.a))
    B_raw = load_pcd(str(args.b)) if args.b else make_demo_scan(A_raw)
    print(f"Raw points: A {len(A_raw.points):,} | B {len(B_raw.points):,}")

    # 2) Preprocess
    A = preprocess(A_raw, VOXEL, NB_NEIGHBORS, STD_RATIO, NORMAL_RADIUS, NORMAL_MAX_NN)
    B = preprocess(B_raw, VOXEL, NB_NEIGHBORS, STD_RATIO, NORMAL_RADIUS, NORMAL_MAX_NN)

    A.paint_uniform_color([0.9, 0.6, 0.1])   # A = orange
    B.paint_uniform_color([0.1, 0.5, 0.9])   # B = blue
    print(f"After downsampling (cell {VOXEL}): A {len(A.points):,} | B {len(B.points):,}")
    print("VIEW: A + B (before ICP)")
    view([A, B])

    # 3a) Global registration: rough pose from shape features
    if args.skip_global:
        start = np.eye(4)
        print("Global registration skipped: ICP starts from the raw pose.")
    else:
        rough = global_register(B, A)
        start = rough.transformation
        print(f"Global fitness={rough.fitness:.4f}, rmse={rough.inlier_rmse:.4f}")

    # 3b) ICP: refine B -> A, starting from that pose
    reg = icp_register(B, A, ICP_MAX_CORR, init=start)
    print(f"ICP fitness={reg.fitness:.4f}, rmse={reg.inlier_rmse:.4f}")
    print("Fitness is the share of B's points that found a partner in A. Near 1.0 = aligned.")

    B_aligned = copy.deepcopy(B)
    B_aligned.transform(reg.transformation)

    print("VIEW: A + B_aligned (after ICP)")
    view([A, B_aligned])

    # 4) Merge
    merged = A + B_aligned
    merged = merged.voxel_down_sample(VOXEL)  # keep it lighter

    print("VIEW: merged cloud")
    view([merged])

    # 5) Mesh reconstruction
    mesh = poisson_mesh(merged, depth=POISSON_DEPTH, density_quantile=DENSITY_Q)
    print("VIEW: mesh (Poisson)")
    view([mesh])

    # 6) Change map
    cmap = change_map(A, B_aligned, threshold=CHANGE_THRESH)
    changed = int((np.asarray(cmap.colors)[:, 1] < 0.4).sum())
    print(f"Changed points: {changed:,} of {len(cmap.points):,} "
          f"({changed / len(cmap.points):.1%}), threshold {CHANGE_THRESH}")
    print("VIEW: change map (A colored by distance to B_aligned)")
    view([cmap])

    # 7) Save the results
    o3d.io.write_point_cloud(str(output_path("twin_merged.ply")), merged)
    o3d.io.write_triangle_mesh(str(output_path("twin_mesh.ply")), mesh)
    o3d.io.write_point_cloud(str(output_path("twin_change_map.ply")), cmap)
    print(f"Mesh: {len(mesh.triangles):,} triangles")
    print(f"Saved twin_merged.ply, twin_mesh.ply, twin_change_map.ply -> {output_path('')}")


if __name__ == "__main__":
    main()
