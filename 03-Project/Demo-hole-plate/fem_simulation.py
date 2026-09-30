import numpy as np
import meshio
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


class LinearElasticMaterial:
    """平面弹性本构，支持平面应力和平面应变"""

    def __init__(self, E: float, nu: float, plane_stress: bool = True):
        self.E = E
        self.nu = nu
        self.plane_stress_mode = plane_stress

    @property
    def D(self) -> np.ndarray:
        if self.plane_stress_mode:
            factor = self.E / (1 - self.nu**2)
            return factor * np.array([
                [1, self.nu, 0],
                [self.nu, 1, 0],
                [0, 0, (1 - self.nu) / 2]
            ])
        else:
            factor = self.E / ((1 + self.nu) * (1 - 2 * self.nu))
            return factor * np.array([
                [1 - self.nu, self.nu, 0],
                [self.nu, 1 - self.nu, 0],
                [0, 0, (1 - 2 * self.nu) / 2]
            ])

class TriangleElement:
    """线性三角单元(3节点)基类"""

    @staticmethod
    def barycentric_area(xy: np.ndarray) -> float:
        x1, y1 = xy[0]
        x2, y2 = xy[1]
        x3, y3 = xy[2]
        return 0.5 * np.linalg.det(np.array([
            [1, x1, y1],
            [1, x2, y2],
            [1, x3, y3]
        ]))

    @staticmethod
    def B_matrix(xy: np.ndarray) -> np.ndarray:
        A = TriangleElement.barycentric_area(xy)
        if A == 0:
            raise ValueError("单元面积为0,节点共线")
        x1, y1 = xy[0]
        x2, y2 = xy[1]
        x3, y3 = xy[2]
        return (1 / (2 * A)) * np.array([
            [y2 - y3, 0, y3 - y1, 0, y1 - y2, 0],
            [0, x3 - x2, 0, x1 - x3, 0, x2 - x1],
            [x3 - x2, y2 - y3, x1 - x3, y3 - y1, x2 - x1, y1 - y2]
        ])

    # 单元刚度矩阵计算
    @staticmethod
    def stiffness(xy: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = TriangleElement.barycentric_area(xy)
        B = TriangleElement.B_matrix(xy)
        ke = A * (B.T @ D @ B)
        return ke, B

    # 单元应力计算
    @staticmethod
    def stress(xy: np.ndarray, u_elem: np.ndarray, D: np.ndarray) -> np.ndarray:
        B = TriangleElement.B_matrix(xy)
        strain = B @ u_elem
        return D @ strain

class FEM2D:
    def __init__(self, mesh_file: str, material: LinearElasticMaterial):
        self.mesh_file = mesh_file
        self.material = material
        self.mesh = None
        self.points = None
        self.triangles = None
        self.line_cells = None
        self.line_tags = None
        self.ndof = 0
        self.K = None
        self.F = None
        self.u = None
        self.fixed_dofs = None
        self.free_dofs = None

    def load_mesh(self):
        self.mesh = meshio.read(self.mesh_file)
        self.points = self.mesh.points[:, :2]
        self.triangles = self.mesh.cells_dict["triangle"]
        self.line_cells = self.mesh.cells_dict.get("line", None)
        self.line_tags = None
        if self.line_cells is not None:
            self.line_tags = self.mesh.cell_data_dict["gmsh:physical"]["line"]

        self.ndof = 2 * len(self.points)

    def assemble_stiffness(self):
        self.K = lil_matrix((self.ndof, self.ndof))
        self.F = np.zeros(self.ndof)

        for tri in self.triangles:
            xy = self.points[tri]
            ke, _ = TriangleElement.stiffness(xy, self.material.D)
            dof = np.empty(6, dtype=int)
            dof[0::2] = 2 * tri
            dof[1::2] = 2 * tri + 1

            for i in range(6):
                for j in range(6):
                    self.K[dof[i], dof[j]] += ke[i, j]

        self.K = csr_matrix(self.K)

    # 边界条件：左边和底边固定，右边位移ux=0.01，上边位移uy=0.01
    def apply_boundary_conditions(self):
        self.u = np.zeros(self.ndof)
        self.fixed_dofs = set()

        if self.line_cells is not None:
            LEFT, RIGHT, TOP, BOTTOM, ELLIPSIS = 1, 2, 3, 4, 5
            for line, tag in zip(self.line_cells, self.line_tags):
                for node in line:
                    if tag == LEFT:
                        self.fixed_dofs.add(2 * node)
                    elif tag == BOTTOM:
                        self.fixed_dofs.add(2 * node + 1)
                    elif tag == RIGHT:
                        self.u[2 * node] = 0.01
                        self.fixed_dofs.add(2 * node)
                    elif tag == TOP:
                        self.u[2 * node + 1] = 0.01
                        self.fixed_dofs.add(2 * node + 1)

        self.fixed_dofs = np.array(sorted(self.fixed_dofs), dtype=int)
        all_dofs = np.arange(self.ndof, dtype=int)
        self.free_dofs = np.setdiff1d(all_dofs, self.fixed_dofs)

    def solve(self):
        K_ff = self.K[self.free_dofs][:, self.free_dofs]
        K_fc = self.K[self.free_dofs][:, self.fixed_dofs]
        F_f = self.F[self.free_dofs] - K_fc @ self.u[self.fixed_dofs]
        self.u[self.free_dofs] = spsolve(K_ff, F_f)

    def compute_stress(self) -> tuple[np.ndarray, np.ndarray]:
        stress = np.zeros((len(self.triangles), 3))
        von_mises = np.zeros(len(self.triangles))

        for i, tri in enumerate(self.triangles):
            xy = self.points[tri]
            dof = np.empty(6, dtype=int)
            dof[0::2] = 2 * tri
            dof[1::2] = 2 * tri + 1
            u_elem = self.u[dof]
            stress[i] = TriangleElement.stress(xy, u_elem, self.material.D)

            sx, sy, txy = stress[i]
            von_mises[i] = np.sqrt(sx**2 + sy**2 - sx * sy + 3 * txy**2)

        return stress, von_mises

    def export_vtk(self, out_file: str, stress: np.ndarray, von_mises: np.ndarray):
        displacement = self.u.reshape(-1, 2)
        mesh_out = meshio.Mesh(
            points=self.points,
            cells=[("triangle", self.triangles)],
            point_data={"displacement": displacement},
            cell_data={"stress": [stress], "von_mises": [von_mises]}
        )
        meshio.write(out_file, mesh_out)

    def run(self, out_file: str = "vtk/result.vtk") -> None:
        self.load_mesh()
        self.assemble_stiffness()
        self.apply_boundary_conditions()
        self.solve()
        stress, von_mises = self.compute_stress()
        self.export_vtk(out_file, stress, von_mises)
        print(f"✅ 计算完成，结果已输出到 {out_file}")


if __name__ == "__main__":
    material = LinearElasticMaterial(E=210e9, nu=0.3, plane_stress=True)
    fem = FEM2D(mesh_file="msh/plate_rotated_ellipse.msh", material=material)
    fem.run("vtk/result.vtk")
