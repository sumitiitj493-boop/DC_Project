# FILE NAME: icp_point_to_plane_uneven_sampling.py
import open3d as o3d
import numpy as np
import copy
import time

def run_icp_visualization_plane(source, target, max_iterations=50):
    """
    Point-to-Plane ICP visualization with proper normal handling.
    This version will handle uneven sampling much better than Point-to-Point.
    """
    
    # Assign distinct colors
    source.paint_uniform_color([1.0, 0.0, 0.7])  # Pink
    target.paint_uniform_color([0.0, 0.7, 1.0])  # Blue
    
    # Setup the visualization window
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Point-to-PLANE ICP (Uneven Sampling)")
    vis.add_geometry(source)
    vis.add_geometry(target)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    opt.point_size = 4.0
    
    print("--- Starting Point-to-PLANE ICP (Uneven Sampling) ---")
    print(f"Source points: {len(source.points)}")
    print(f"Target points: {len(target.points)}")
    print(f"Target has normals: {target.has_normals()}")
    
    # Point-to-Plane estimation method
    estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    
    # Single iteration criteria
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1)
    
    current_transform = np.eye(4)
    
    for i in range(max_iterations):
        # Run one ICP iteration
        reg_step = o3d.pipelines.registration.registration_icp(
            source, target,
            max_correspondence_distance=0.02,
            init=np.eye(4),  # Always use identity for incremental transform
            estimation_method=estimation_method,
            criteria=criteria
        )
        
        # Get the incremental transformation
        dT = reg_step.transformation
        
        # Apply the transformation
        source.transform(dT)
        current_transform = dT @ current_transform
        
        # Color transition: Pink -> Green
        c = min(i / (max_iterations * 0.8), 1.0)
        source.paint_uniform_color([1 - c, c, 0.7 - 0.7*c])
        
        vis.update_geometry(source)
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.15)
        
        # Check convergence
        if np.linalg.norm(dT - np.eye(4)) < 1e-6 and i > 5:
            print(f"✓ Converged at iteration {i+1}")
            print(f"  Final fitness: {reg_step.fitness:.4f}")
            print(f"  Final RMSE: {reg_step.inlier_rmse:.6f}")
            break
    else:
        print(f"✓ Completed {max_iterations} iterations")
        print(f"  Final fitness: {reg_step.fitness:.4f}")
        print(f"  Final RMSE: {reg_step.inlier_rmse:.6f}")
    
    print("--- Point-to-Plane ICP Finished ---")
    source.paint_uniform_color([0.0, 1.0, 0.0])  # Final Green
    vis.update_geometry(source)
    vis.run()
    vis.destroy_window()
    
    return current_transform

# --- Main Code ---
if __name__ == "__main__":
    # 1. Load Data
    print("Loading Bunny Mesh...")
    bunny_mesh = o3d.data.BunnyMesh()
    mesh = o3d.io.read_triangle_mesh(bunny_mesh.path)
    mesh.compute_vertex_normals()
    
    # 2. Create Target (Uniformly Sampled)
    print("\nCreating uniformly sampled target cloud...")
    target_num_points = 2000
    target = mesh.sample_points_poisson_disk(number_of_points=target_num_points)
    
    # !!! CRITICAL: Estimate normals for the target point cloud !!!
    target.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
    )
    target.orient_normals_consistent_tangent_plane(k=15)
    
    print(f"✓ Target: {len(target.points)} points with normals")
    
    # 3. Create Source (UNEVENLY Sampled) - Same as your Point-to-Point version
    print("\nCreating unevenly sampled source cloud...")
    
    # Sample many points initially
    temp_pcd = mesh.sample_points_uniformly(number_of_points=target_num_points * 10)
    temp_points = np.asarray(temp_pcd.points)
    
    # Find bounding box
    min_bound = mesh.get_min_bound()
    max_bound = mesh.get_max_bound()
    
    # Split along y-axis (height)
    split_y = (min_bound[1] + max_bound[1]) * 0.4  # Split at 40% height
    
    # Dense region (head/ears - upper part)
    dense_mask = temp_points[:, 1] > split_y
    dense_points = temp_points[dense_mask]
    
    # Sparse region (base - lower part)
    sparse_mask = temp_points[:, 1] <= split_y
    sparse_points_all = temp_points[sparse_mask]
    
    # Create uneven distribution: 90% dense, 10% sparse
    num_dense = int(target_num_points * 0.9)
    num_sparse = target_num_points - num_dense
    
    # Randomly select points
    dense_indices = np.random.choice(len(dense_points), num_dense, replace=False)
    final_dense_points = dense_points[dense_indices]
    
    sparse_indices = np.random.choice(len(sparse_points_all), num_sparse, replace=False)
    final_sparse_points = sparse_points_all[sparse_indices]
    
    # Combine into source point cloud
    final_source_points = np.vstack((final_dense_points, final_sparse_points))
    
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(final_source_points)
    
    # !!! CRITICAL: Estimate normals for the source point cloud !!!
    source.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
    )
    source.orient_normals_consistent_tangent_plane(k=15)
    
    print(f"✓ Source: {len(source.points)} points (Dense: {num_dense}, Sparse: {num_sparse}) with normals")
    
    # 4. Create Initial Misalignment
    print("\nApplying initial misalignment...")
    theta = np.radians(30)
    R_init = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    t_init = np.array([0.05, 0.02, 0.03])
    
    T_init = np.eye(4)
    T_init[:3, :3] = R_init
    T_init[:3, 3] = t_init
    
    source.transform(T_init)
    
    # 5. Run Point-to-Plane ICP
    print("\n" + "="*60)
    print("RUNNING POINT-TO-PLANE ICP ON UNEVENLY SAMPLED DATA")
    print("="*60)
    final_transform = run_icp_visualization_plane(source, target, max_iterations=50)
    
    print("\n" + "="*60)
    print("KEY OBSERVATIONS:")
    print("="*60)
    print("✓ Point-to-Plane ICP handles uneven sampling MUCH better!")
    print("✓ The alignment 'glides' along the surface smoothly")
    print("✓ Dense regions don't dominate the optimization")
    print("✓ The algorithm finds perpendicular distances to tangent planes")
    print("✓ This prevents the 'pull' effect from dense point clusters")
    print("="*60)