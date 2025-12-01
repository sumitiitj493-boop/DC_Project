"""
Iterative Closest Point (ICP) Algorithm Demo using Open3D
----------------------------------------------------------
The ICP algorithm aligns two 3D point clouds by iteratively:
  1. Finding nearest neighbors between source and target.
  2. Estimating the best rigid transformation (R, t).
  3. Applying the transformation to the source.
  4. Repeating until convergence.

Applications:
 - 3D Reconstruction: merging multiple scans of an object
 - SLAM: robot localization & mapping
 - Medical Imaging: aligning CT/MRI scans
 - Computer Vision: object recognition & pose estimation
"""

import open3d as o3d
import numpy as np
import copy
import time


# ------------------------------------------------------------
# Helper: Find Nearest Neighbors
# ------------------------------------------------------------
def find_nearest_neighbors(source, target):
    """Return for each source point the nearest point in target."""
    target_tree = o3d.geometry.KDTreeFlann(target)
    target_points = np.asarray(target.points)
    source_points = np.asarray(source.points)
    matches = []

    for p in source_points:
        [_, idx, _] = target_tree.search_knn_vector_3d(p, 1)
        matches.append(target_points[idx[0]])

    return np.asarray(matches)


# ------------------------------------------------------------
# Helper: Rotation Matrix → Axis-Angle
# ------------------------------------------------------------
def rotation_to_axis_angle(R):
    """Convert rotation matrix to axis-angle (for smooth interpolation)."""
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if np.isclose(angle, 0):
        axis = np.array([0, 0, 1])
    else:
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ])
        axis = axis / np.linalg.norm(axis)
    return axis, angle


# ------------------------------------------------------------
# Main ICP Algorithm
# ------------------------------------------------------------
def iterative_closest_point(source, target, visualize=True):
    """
    Perform ICP registration between source and target point clouds.
    """
    # Assign colors for clarity
    source.paint_uniform_color([1.0, 0.706, 0.0])  # Orange - moving
    target.paint_uniform_color([0.0, 0.651, 0.929])  # Blue - fixed

    # Initial misalignment
    init_transform = np.eye(4)
    init_transform[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz((0.8, -0.7, 0.6))
    init_transform[:3, 3] = [0.25, 0.18, 0.15]
    source.transform(init_transform)

    # Optional visualization setup
    if visualize:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Iterative Closest Point - Live Demo")
        vis.add_geometry(source)
        vis.add_geometry(target)

        opt = vis.get_render_option()
        opt.background_color = np.asarray([0, 0, 0])
        opt.point_size = 3.5

    # ICP parameters
    max_iterations = 80
    threshold = 1e-5
    prev_error = float("inf")
    total_transform = np.eye(4)

    print("\nICP Alignment Process\n" + "=" * 60)
    print(f"{'Iter':<10} {'Error':<15} {'ΔError':<15}")
    print("-" * 60)

    for i in range(max_iterations):
        # 1. Find closest points
        matched_points = find_nearest_neighbors(source, target)
        src_pts = np.asarray(source.points)
        tgt_pts = matched_points

        # 2. Compute centroids
        src_centroid = np.mean(src_pts, axis=0)
        tgt_centroid = np.mean(tgt_pts, axis=0)

        # 3. Subtract centroids
        src_centered = src_pts - src_centroid
        tgt_centered = tgt_pts - tgt_centroid

        # 4. Compute rotation using SVD
        H = src_centered.T @ tgt_centered
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = tgt_centroid - R @ src_centroid

        # Smooth transformation step
        axis, angle = rotation_to_axis_angle(R)
        step = 0.3
        new_R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle * step)
        new_t = step * t

        delta_T = np.eye(4)
        delta_T[:3, :3] = new_R
        delta_T[:3, 3] = new_t

        source.transform(delta_T)
        total_transform = delta_T @ total_transform

        # 5. Compute error
        error = np.mean(np.linalg.norm(tgt_pts - (R @ src_pts.T).T - t, axis=1))
        dE = abs(prev_error - error)
        print(f"{i:<10} {error:<15.6f} {dE:<15.6f}")

        # Visualize update
        if visualize:
            vis.update_geometry(source)
            vis.poll_events()
            vis.update_renderer()
            time.sleep(0.25)

        if dE < threshold:
            print(f"\n✓ Converged at iteration {i}, Final Error = {error:.6f}")
            break
        prev_error = error

    if visualize:
        merged = source + target
        merged = merged.voxel_down_sample(0.0015)
        merged.estimate_normals()
        vis.clear_geometries()
        vis.add_geometry(merged)
        print("\nPress Q to close window...")
        vis.run()
        vis.destroy_window()

    return total_transform


# ------------------------------------------------------------
# Run Demo with Stanford Bunny
# ------------------------------------------------------------
if __name__ == "_main_":
    print("\nLoading Stanford Bunny point cloud...")
    bunny = o3d.data.BunnyMesh()
    mesh = o3d.io.read_triangle_mesh(bunny.path)
    mesh.compute_vertex_normals()
    bunny_pcd = mesh.sample_points_poisson_disk(2500)

    source = copy.deepcopy(bunny_pcd)
    target = bunny_pcd

    transform = iterative_closest_point(source, target, visualize=True)
    print("\nFinal Transformation:\n", transform)