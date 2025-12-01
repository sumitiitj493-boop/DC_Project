# FILE NAME: icp_point_to_point_STRUGGLE_DEMO.py

import open3d as o3d
import numpy as np
import copy
import time

# --- DATA GENERATION (THE "MEDIUM-BAD DATA") ---

def generate_medium_bad_data():
    """
    Generates 'Medium-Bad Data'.
    Target (Y) = A parabola with a dense cluster on one end.
    Source (X) = The same parabola, slightly transformed.
    """
    print("Generating 'Medium-Bad Data' (Parabola with cluster)...")
    
    # --- 1. Target (Blue): A parabola + a dense cluster ---
    # The main parabola: y = 0.1 * x^2
    x_main = np.linspace(-5, 5, 200)
    y_main = 0.1 * x_main**2
    target_main = np.zeros((200, 3))
    target_main[:, 0] = x_main
    target_main[:, 1] = y_main
    
    # The "dense cluster" at the end (around x=5)
    # 200 points in a tiny area
    target_cluster = np.random.rand(200, 3) - 0.5 # Centered at 0
    target_cluster *= 0.2 # Make the cluster small
    target_cluster[:, 0] += 5.0 # Move to x=5
    target_cluster[:, 1] += 2.5 # Move to y=2.5 (0.1 * 5^2)
    
    target_points = np.vstack((target_main, target_cluster))
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_points)
    target_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))

    # --- 2. Source (Orange): The same parabola, transformed ---
    # We only take the 'main' part for the source (no cluster)
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(target_main)
    source_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
    
    # --- 3. Apply initial misalignment to the Source ---
    theta = np.radians(15) # Rotate by 15 degrees
    t_init = np.array([0.5, 0.5, 0]) # Shift it
    R_init = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    T_init = np.eye(4)
    T_init[:3, :3] = R_init
    T_init[:3, 3] = t_init
    source_pcd.transform(T_init)

    return source_pcd, target_pcd

# --- ICP CORE FUNCTIONS (POINT-TO-POINT) ---

def find_nearest_neighbors(source_pcd, target_pcd):
    """
    Step 1: Find Correspondences (Nearest Neighbors)
    """
    pcd_tree = o3d.geometry.KDTreeFlann(target_pcd)
    source_points = np.asarray(source_pcd.points)
    correspondences = []
    
    for i in range(len(source_points)):
        current_point = source_points[i]
        [k, idx, _] = pcd_tree.search_knn_vector_3d(current_point, 1)
        if k > 0:
            correspondences.append([i, idx[0]])
            
    return np.array(correspondences)

def find_point_to_point_transform(source_points, target_points):
    """
    Step 2: Find Optimal R and t (Our SVD Method)
    """
    mu_x = np.mean(source_points, axis=0)
    mu_y = np.mean(target_points, axis=0)
    X_prime = source_points - mu_x
    Y_prime = target_points - mu_y
    C = Y_prime.T @ X_prime
    U, S, Vt = np.linalg.svd(C)
    R_opt = U @ Vt
    
    if np.linalg.det(R_opt) < 0:
        U_fixed = U.copy()
        U_fixed[:, -1] *= -1
        R_opt = U_fixed @ Vt
        
    t_opt = mu_y - R_opt @ mu_x
    
    transformation = np.eye(4)
    transformation[:3, :3] = R_opt
    transformation[:3, 3] = t_opt
    
    return transformation

# --- VISUALIZATION FUNCTION ---

def run_icp_visualization(source, target, max_iterations=50):
    """
    The main visualization loop to show the step-by-step alignment.
    """
    source.paint_uniform_color([1.0, 0.7, 0.0]) # Orange
    target.paint_uniform_color([0.0, 0.7, 1.0]) # Blue

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Point-to-Point STRUGGLE on Medium-Bad Data")
    vis.add_geometry(source)
    vis.add_geometry(target)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    opt.point_size = 5.0

    print("--- Starting Point-to-Point (Watch it struggle!) ---")
    
    current_transform = np.eye(4)

    for i in range(max_iterations):
        # ----- STEP 1: FIND CORRESPONDENCES -----
        correspondences = find_nearest_neighbors(source, target)
        
        P_source = np.asarray(source.points)[correspondences[:, 0]]
        P_target = np.asarray(target.points)[correspondences[:, 1]]
        
        # ----- STEP 2: FIND R AND t (SVD) -----
        # The cluster will create a "biased" set of pairs
        dT = find_point_to_point_transform(P_source, P_target)

        source.transform(dT)
        current_transform = dT @ current_transform

        # ----- Visualize -----
        # Change color from Orange -> Red (to show a bad result)
        c = min(i / (max_iterations * 0.8), 1.0)
        source.paint_uniform_color([1.0, 0.7 - 0.7*c, 0.0])
        
        vis.update_geometry(source)
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.10) # 100ms delay

        if np.linalg.norm(dT - np.eye(4)) < 0.001:
            print(f"Converged (to a bad local minimum) at iteration {i+1}")
            break
            
    print("--- ICP Finished (Notice the imperfect alignment!) ---")
    source.paint_uniform_color([1.0, 0.0, 0.0]) # Final Red
    vis.update_geometry(source)
    vis.run()
    vis.destroy_window()

# --- Main Code ---
if __name__ == "__main__":
    
    # 1. Generate the "Medium-Bad Data"
    source, target = generate_medium_bad_data()
    
    # 2. Run the Point-to-Point ICP on it
    run_icp_visualization(source, target)