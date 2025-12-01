import open3d as o3d
import numpy as np
import copy
import time

def find_nearest_neighbors(source_pcd, target_pcd):
    """
    Step 1: Find Correspondences (Nearest Neighbors)
    We use a KD-Tree, as discussed, for an efficient search.
    """
    # Build the KD-Tree from the target point cloud (for fast lookup)
    pcd_tree = o3d.geometry.KDTreeFlann(target_pcd)
    
    source_points = np.asarray(source_pcd.points)
    
    correspondences = []
    
    # For each point in the source cloud...
    for i in range(len(source_points)):
        current_point = source_points[i]
        
        # ...find the 1-closest neighbor in the target tree.
        [k, idx, _] = pcd_tree.search_knn_vector_3d(current_point, 1)
        
        if k > 0:
            # Store the pair as (source_index, target_index)
            correspondences.append([i, idx[0]])
            
    return np.array(correspondences)

def find_point_to_point_transform(source_points, target_points):
    """
    Step 2: Find Optimal R and t (Our SVD Method)
    This function implements the exact SVD theory we discussed.
    """
    
    # --- 1. Calculate Centroids (mu_X and mu_Y) ---
    mu_x = np.mean(source_points, axis=0)
    mu_y = np.mean(target_points, axis=0)
    
    # --- 2. Center the points (create x' and y') ---
    X_prime = source_points - mu_x
    Y_prime = target_points - mu_y
    
    # --- 3. Build the Cross-Covariance Matrix 'C' ---
    # As discussed: C = Sum(y_i' * x_i'^T)
    # In Numpy, this is efficiently calculated as:
    C = Y_prime.T @ X_prime
    
    # --- 4. Call SVD (Singular Value Decomposition) ---
    # C = U * Sigma * V^T
    U, S, Vt = np.linalg.svd(C)
    
    # --- 5. Calculate the Optimal Rotation (R_opt) ---
    # R_opt = U @ V^T
    R_opt = U @ Vt
    
    # --- 6. Check for the "Reflection" case ---
    # If det(R) = -1, it's a reflection, not a proper rotation.
    if np.linalg.det(R_opt) < 0:
        # We must fix it by flipping the last column of U or V
        U_fixed = U.copy()
        U_fixed[:, -1] *= -1
        R_opt = U_fixed @ Vt
        
    # --- 7. Calculate the Optimal Translation (t_opt) ---
    # t_opt = mu_Y - R_opt * mu_X
    t_opt = mu_y - R_opt @ mu_x
    
    # --- 8. Create the final 4x4 Transformation Matrix ---
    transformation = np.eye(4)
    transformation[:3, :3] = R_opt
    transformation[:3, 3] = t_opt
    
    return transformation

def run_icp_visualization(source, target, max_iterations=50):
    """
    The main visualization loop to show the step-by-step alignment.
    """
    
    # Assign distinct colors
    source.paint_uniform_color([1.0, 0.7, 0.0]) # Orange
    target.paint_uniform_color([0.0, 0.7, 1.0]) # Blue

    # Setup the visualization window
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP Point-to-Point (Explainable SVD)")
    vis.add_geometry(source)
    vis.add_geometry(target)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    opt.point_size = 4.0

    print("--- Starting Point-to-Point ICP (Custom SVD) ---")
    
    current_transform = np.eye(4)

    for i in range(max_iterations):
        # ----- STEP 1: FIND CORRESPONDENCES (Matching) -----
        correspondences = find_nearest_neighbors(source, target)
        
        # Simple Outlier Rejection (based on distance)
        P_source = np.asarray(source.points)[correspondences[:, 0]]
        P_target = np.asarray(target.points)[correspondences[:, 1]]
        
        distances = np.linalg.norm(P_source - P_target, axis=1)
        median_dist = np.median(distances)
        threshold = median_dist * 2.0 # A simple threshold
        
        inliers = distances < threshold
        P_source_inliers = P_source[inliers]
        P_target_inliers = P_target[inliers]

        if len(P_source_inliers) < 10:
            print("Not enough inliers. Stopping.")
            break

        # ----- STEP 2: FIND R AND t (Minimizing) -----
        # This is our explainable function!
        dT = find_point_to_point_transform(P_source_inliers, P_target_inliers)

        # ----- Apply the new transform -----
        source.transform(dT)
        current_transform = dT @ current_transform # Update the total transform

        # ----- Visualize -----
        # Slowly change color from Orange -> Green
        c = min(i / (max_iterations * 0.8), 1.0) # 80% to green
        source.paint_uniform_color([1 - c, 0.7 + 0.3*c, 0.0])
        
        vis.update_geometry(source)
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.15) # Slow down for visualization

        # Check for convergence
        if np.linalg.norm(dT - np.eye(4)) < 0.001:
            print(f"Converged at iteration {i+1}")
            break
            
    print("--- ICP Finished ---")
    source.paint_uniform_color([0.0, 1.0, 0.0]) # Final Green
    vis.update_geometry(source)
    vis.run()
    vis.destroy_window()

# --- Main Code ---
if __name__ == "__main__":
    # 1. Load Data
    print("Loading Bunny Mesh...")
    bunny_mesh = o3d.data.BunnyMesh()
    mesh = o3d.io.read_triangle_mesh(bunny_mesh.path)
    mesh.compute_vertex_normals() # Normals are needed for Point-to-Plane
    
    # 2. Create Target (Uniformly Sampled)
    # The target is our "ground truth" and is sampled evenly.
    target_num_points = 2000
    target = mesh.sample_points_poisson_disk(number_of_points=target_num_points)
    target.paint_uniform_color([0.5, 0.5, 0.5]) # Grey
    
    # 3. Create Source (UNEVENLY Sampled)
    print("Creating unevenly sampled source cloud...")
    
    # We'll sample *more* points initially
    temp_pcd = mesh.sample_points_uniformly(number_of_points=target_num_points * 10)
    temp_points = np.asarray(temp_pcd.points)
    
    # Find the bounding box to determine a split point
    min_bound = mesh.get_min_bound()
    max_bound = mesh.get_max_bound()
    
    # Let's split the bunny along the y-axis (its height)
    # We'll make the base (lower y values) very sparse
    # and the head/ears (higher y values) very dense.
    split_y = (min_bound[1] + max_bound[1]) * 0.4 # Split at 40% of height
    
    # Get dense points (the head/ears)
    dense_mask = temp_points[:, 1] > split_y
    dense_points = temp_points[dense_mask]
    
    # Get sparse points (the base)
    sparse_mask = temp_points[:, 1] <= split_y
    sparse_points_all = temp_points[sparse_mask]
    
    # Drastically sub-sample the sparse points
    # We want the *total* number of points to be ~target_num_points
    # Let's aim for 90% dense, 10% sparse
    num_dense = int(target_num_points * 0.99)
    num_sparse = target_num_points - num_dense # 10%
    
    # Select the points
    dense_indices = np.random.choice(len(dense_points), num_dense, replace=False)
    final_dense_points = dense_points[dense_indices]
    
    sparse_indices = np.random.choice(len(sparse_points_all), num_sparse, replace=False)
    final_sparse_points = sparse_points_all[sparse_indices]
    
    # Combine them into the final source point cloud
    final_source_points = np.vstack((final_dense_points, final_sparse_points))
    
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(final_source_points)
    
    print(f"Target has {len(target.points)} points (Uniform)")
    print(f"Source has {len(source.points)} points (Uneven: {num_dense} dense, {num_sparse} sparse)")
    
    # 4. Create Initial Misalignment for the Source (same as before)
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
    
    # 5. Run ICP
    # We will see this fail or converge very poorly.
    run_icp_visualization(source, target)