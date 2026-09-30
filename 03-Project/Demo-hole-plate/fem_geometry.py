import gmsh
import math

gmsh.initialize()
gmsh.model.add("plate_with_rotated_ellipse")

# =====================
# 参数
# =====================
L = 12.
H = 8.
a = 4.      # 长轴
b = 3.      # 短轴
angle = 45  # 角度（度）

SizeMin = 0.2 # 椭圆附近网格尺寸
SizeMax = 1.0 # 远离椭圆网格尺寸
DistMin = 0.3 # 距离椭圆的起始距离
DistMax = 4.2 # 距离椭圆的过渡距离

cx, cy = L/2, H/2  # 椭圆中心

# =====================
# 1️⃣ 矩形
# =====================
rect = gmsh.model.occ.addRectangle(0, 0, 0, L, H)

# =====================
# 2️⃣ 椭圆
# =====================
ellipse = gmsh.model.occ.addDisk(cx, cy, 0, a/2, b/2)

# =====================
# 3️⃣ 旋转
# =====================
gmsh.model.occ.rotate(
    [(2, ellipse)],
    cx, cy, 0,
    0, 0, 1,
    math.radians(angle)
)

# =====================
# 4️⃣ 布尔切割
# =====================
plate, tool = gmsh.model.occ.cut(
    [(2, rect)],
    [(2, ellipse)]
)

# ⚠️ 一定要同步
gmsh.model.occ.synchronize()

# =====================
# 5️⃣ 获取平面域表面和椭圆边界
# =====================
# plate[0] = (2, surface_tag)
ellipse_boundary = gmsh.model.getBoundary(
    tool[0],
    oriented=False
)
ellipse_curves = [tag for (dim, tag) in ellipse_boundary if dim == 1]

plate_surfaces = [tag for dim, tag in plate if dim == 2]
if not plate_surfaces:
    # 有时需要从所有实体中找
    all_surfaces = gmsh.model.getEntities(2)
    plate_surfaces = [tag for dim, tag in all_surfaces]
# 创建 Physical Surface（这是让 2D 单元被输出的关键）
gmsh.model.addPhysicalGroup(2, plate_surfaces, 6)   # 编号随便，只要不冲突
gmsh.model.setPhysicalName(2, 6, "Plate")           # 或 "Domain"

# =====================
# 6️⃣ 获取所有边界并分类
# =====================
all_curves = gmsh.model.getEntities(1)

left, right, top, bottom = [], [], [], []
tol = 1e-6

for dim, tag in all_curves:
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)

    xc = (xmin + xmax) / 2
    yc = (ymin + ymax) / 2

    if abs(xc - 0) < tol:
        left.append(tag)
    elif abs(xc - L) < tol:
        right.append(tag)
    elif abs(yc - H) < tol:
        top.append(tag)
    elif abs(yc - 0) < tol:
        bottom.append(tag)

# Physical Group（🔥 就放这里）
gmsh.model.addPhysicalGroup(1, left, 1)
gmsh.model.setPhysicalName(1, 1, "Left")

gmsh.model.addPhysicalGroup(1, right, 2)
gmsh.model.setPhysicalName(1, 2, "Right")

gmsh.model.addPhysicalGroup(1, top, 3)
gmsh.model.setPhysicalName(1, 3, "Top")

gmsh.model.addPhysicalGroup(1, bottom, 4)
gmsh.model.setPhysicalName(1, 4, "Bottom")

gmsh.model.addPhysicalGroup(1, ellipse_curves, 5)
gmsh.model.setPhysicalName(1, 5, "Hole")

# =====================
# 7️⃣ Distance field
# =====================
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

field = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(field, "EdgesList", ellipse_curves)

# =====================
# 8️⃣ Threshold field
# =====================
th = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(th, "InField", field)
gmsh.model.mesh.field.setNumber(th, "SizeMin", SizeMin)  # 椭圆附近
gmsh.model.mesh.field.setNumber(th, "SizeMax", SizeMax)  # 远处
gmsh.model.mesh.field.setNumber(th, "DistMin", DistMin)  # 起始距离
gmsh.model.mesh.field.setNumber(th, "DistMax", DistMax)   # 过渡距离

# =====================
# 9️⃣ 设置背景网格场
# =====================
gmsh.model.mesh.field.setAsBackgroundMesh(th)

# =====================
# 🔟 生成网格
# =====================
gmsh.model.mesh.generate(2)

gmsh.write("msh/plate_rotated_ellipse.msh")

gmsh.fltk.run()
gmsh.finalize()

