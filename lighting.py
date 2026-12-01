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

def toon_shade(intensity):
    """
    Преобразует линейную интенсивность света в ступенчатую (Toon Shading).
    Создает эффект мультяшной закраски с четкими границами теней.
    """
    if intensity > 0.95: return 1.0   # Блик
    elif intensity > 0.7: return 0.8  # Свет
    elif intensity > 0.4: return 0.5  # Полутень
    elif intensity > 0.1: return 0.2  # Тень
    else: return 0.05                 # Глубокая тень


def rasterize_triangle_phong(v1, v2, v3, n1, n2, n3, light_pos, object_color, 
                             z_buffer, color_buffer, w, h, barycentric_fn, is_toon=False):
    """
    Растеризация треугольника с интерполяцией нормалей (Шейдинг Фонга).
    """
    min_x = max(0, min(v1[0], v2[0], v3[0]))
    max_x = min(w - 1, max(v1[0], v2[0], v3[0]))
    min_y = max(0, min(v1[1], v2[1], v3[1]))
    max_y = min(h - 1, max(v1[1], v2[1], v3[1]))
    
    obj_c = object_color.astype(float)

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            w1, w2, w3 = barycentric_fn(x, y, v1, v2, v3)
            if w1 >= 0 and w2 >= 0 and w3 >= 0:
                z = w1 * v1[2] + w2 * v2[2] + w3 * v3[2]

                if z > z_buffer[y, x]:
                    z_buffer[y, x] = z
                    
                    nx = w1*n1[0] + w2*n2[0] + w3*n3[0]
                    ny = w1*n1[1] + w2*n2[1] + w3*n3[1]
                    nz = w1*n1[2] + w2*n2[2] + w3*n3[2]
                    
                    norm_len = np.sqrt(nx*nx + ny*ny + nz*nz)
                    if norm_len > 1e-6:
                        nx /= norm_len
                        ny /= norm_len
                        nz /= norm_len
                    else:
                        nx, ny, nz = 0, 0, 1
        
                    L = light_pos / max(np.linalg.norm(light_pos), 1e-6)
                    
                    N_dot_L = nx*L[0] + ny*L[1] + nz*L[2]
                    intensity = max(N_dot_L, 0.0)
                    
                    if is_toon:
                        intensity = toon_shade(intensity)
                        
                    r = int(np.clip(obj_c[0] * intensity, 0, 255))
                    g = int(np.clip(obj_c[1] * intensity, 0, 255))
                    b = int(np.clip(obj_c[2] * intensity, 0, 255))
                    color_buffer[y, x] = [r, g, b]