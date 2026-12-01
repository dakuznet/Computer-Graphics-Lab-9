# lighting.py
import numpy as np


def compute_vertex_normals(polyhedron):
    n_verts = len(polyhedron.vertices)
    normals = [np.zeros(3, dtype=float) for _ in range(n_verts)]

    for face in polyhedron.faces:
        fn = face.normal(polyhedron.vertices)
        for idx in face.indices:
            normals[idx] += fn

    vertex_normals = []
    for n in normals:
        norm = np.linalg.norm(n)
        if norm > 1e-12:
            vertex_normals.append(n / norm)
        else:
            vertex_normals.append(np.array([0.0, 0.0, 1.0]))

    return vertex_normals


def compute_lambert_colors(vertices, vertex_normals, light_pos, object_color):
    colors = []
    obj_c = object_color.astype(float)

    for i, p in enumerate(vertices):
        n = vertex_normals[i]
        L = light_pos - np.array([p.x, p.y, p.z])
        L_norm = L / max(np.linalg.norm(L), 1e-6)
        
        intensity = max(float(np.dot(n, L_norm)), 0.0)
        
        r = int(np.clip(obj_c[0] * intensity, 0, 255))
        g = int(np.clip(obj_c[1] * intensity, 0, 255))
        b = int(np.clip(obj_c[2] * intensity, 0, 255))
        colors.append(np.array([r, g, b], dtype=np.uint8))

    return colors


def rasterize_triangle_guro(v1, v2, v3, c1, c2, c3, z_buffer, color_buffer, w, h, barycentric_fn):
    min_x = max(0, min(v1[0], v2[0], v3[0]))
    max_x = min(w - 1, max(v1[0], v2[0], v3[0]))
    min_y = max(0, min(v1[1], v2[1], v3[1]))
    max_y = min(h - 1, max(v1[1], v2[1], v3[1]))

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            w1, w2, w3 = barycentric_fn(x, y, v1, v2, v3)
            if w1 >= 0 and w2 >= 0 and w3 >= 0:
                z = w1 * v1[2] + w2 * v2[2] + w3 * v3[2]

                if z > z_buffer[y, x]:
                    z_buffer[y, x] = z
                    r = int(np.clip(w1*c1[0] + w2*c2[0] + w3*c3[0], 0, 255))
                    g = int(np.clip(w1*c1[1] + w2*c2[1] + w3*c3[1], 0, 255))
                    b = int(np.clip(w1*c1[2] + w2*c2[2] + w3*c3[2], 0, 255))
                    color_buffer[y, x] = [r, g, b]