import pyvista as pv
import numpy as np

def visualize_fun1(mode):
    mesh = pv.read("vtk/result.vtk")

    # 计算位移大小（用于云图显示）
    displacement = mesh["displacement"]
    # displacement_magnitude = np.linalg.norm(displacement, axis=1)  # 错误：应该是 axis=1

    # 显示 x 方向位移
    displacement_x = displacement[:, 0]

    # 显示 y 方向位移
    displacement_y = displacement[:, 1]

    # 变形
    warped = mesh.warp_by_vector("displacement", factor=1.0)
    warped["displacement_x"] = displacement_x
    warped["displacement_y"] = displacement_y
    warped["von_mises"] = mesh["von_mises"]

    # 显示位移总大小
    # displacement_magnitude = np.linalg.norm(displacement, axis=1)
    # warped["displacement_magnitude"] = displacement_magnitude

    # 画图
    plotter = pv.Plotter()

    if mode == "x":
        plotter.add_mesh(warped, scalars="displacement_x", cmap="jet", show_edges=False)
    elif mode == "y":
        plotter.add_mesh(warped, scalars="displacement_y", cmap="jet", show_edges=False)
    elif mode == "von_mises":
        plotter.add_mesh(warped, scalars="von_mises", cmap="jet", show_edges=False)
    plotter.show()

if __name__ == "__main__":
    visualize_fun1("von_mises") 
