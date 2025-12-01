# FILE NAME: icp_point_to_plane_demo.py

import open3d as o3d
import numpy as np
import copy
import time

def run_icp_visualization_plane(source, target, max_iterations=30):
    """
    Main visualization loop using the Point-to-Plane error metric.
    """
    
    # Assign distinct colors
    source.paint_uniform_color([1.0, 0.0, 0.7]) # Pink
    target.paint_uniform_color([0.0, 0.7, 1.0]) # Blue

    # Setup the visualization window
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP Point-to-PLANE (Gliding Effect)")
    vis.add_geometry(source)
    vis.add_geometry(target)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    opt.point_size = 4.0

    print("--- Starting Point-to-PLANE ICP (Open3D Solver) ---")
    
    # This is the Point-to-Plane error formula/solver
    estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    
    # We will run the loop manually, so we tell Open3D
    # to only run ONE iteration at a time.
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1)
    
    current_transform = np.eye(4)

    for i in range(max_iterations):
        
        # ----- Call Open3D's 1-Step ICP -----
        # We ask Open3D to run just one iteration
        # using the Point-to-Plane method.
        reg_step = o3d.pipelines.registration.registration_icp(
            source, target,
            max_correspondence_distance=0.02, # Use only close points
            init=current_transform, # Start from the last position
            estimation_method=estimation_method,
            criteria=criteria # Apply the "max_iteration=1" rule
        )
        
        # Get the new transformation
        dT = reg_step.transformation
        
        # ----- Apply Transform -----
        # In this method, 'dT' is the *total* transform, not relative
        # So we must apply it to the *original* source points
        # Easiest way is to just apply the new total transform
        source.transform(dT)
        current_transform = dT # Store the new total transform

        # ----- Visualize -----
        # Slowly change color from Pink -> Green
        c = min(i / (max_iterations * 0.8), 1.0) 
        source.paint_uniform_color([1 - c, c, 0.7 - 0.7*c])
        
        vis.update_geometry(source)
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.25) # Slow down to see the "gliding"

        # Check for convergence (if the transform barely changed)
        if np.linalg.norm(reg_step.transformation - np.eye(4)) < 1e-6 and i > 0:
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
    
    # !!! NORMALS ARE ESSENTIAL FOR POINT-TO-PLANE !!!
    mesh.compute_vertex_normals() 
    
    # Create point cloud from mesh
    pcd = mesh.sample_points_poisson_disk(number_of_points=2000)
    pcd.paint_uniform_color([0.5, 0.5, 0.5])
    
    # 2. Create Source and Target
    target = copy.deepcopy(pcd)
    source = copy.deepcopy(pcd)
    
    # 3. Create Initial Misalignment for the Source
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
    
    # 4. Run ICP
    run_icp_visualization_plane(source, target)