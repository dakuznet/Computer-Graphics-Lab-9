import tkinter as tk
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageTk

import projection as prj


def make_checker(size=256, cells=8):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            u = x / size
            v = 1 - y / size
            dark = (x * cells // size + y * cells // size) % 2
            k = 0.5 if dark else 1.0
            img[y, x] = (int(255 * u * k), int(255 * v * k), int(150 * k))
    return img


def face_uvs(n):
    if n == 3:
        return [(0, 0), (1, 0), (0.5, 1)]
    if n == 4:
        return [(0, 0), (1, 0), (1, 1), (0, 1)]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(0.5 + 0.5 * np.cos(t), 0.5 + 0.5 * np.sin(t)) for t in a]


def outward_normal(poly, face):
    n = face.normal(poly.vertices)
    c = poly.center()
    m = face.centroid(poly.vertices)
    to_face = np.array([m.x - c.x, m.y - c.y, m.z - c.z])
    if np.dot(n, to_face) < 0:
        n = -n
    return n


def draw_triangle(p1, p2, p3, t1, t2, t3, tex, zbuf, img):
    h, w = zbuf.shape
    th, tw = tex.shape[:2]

    min_x = max(int(min(p1[0], p2[0], p3[0])), 0)
    max_x = min(int(max(p1[0], p2[0], p3[0])) + 1, w - 1)
    min_y = max(int(min(p1[1], p2[1], p3[1])), 0)
    max_y = min(int(max(p1[1], p2[1], p3[1])) + 1, h - 1)

    den = (p2[1] - p3[1]) * (p1[0] - p3[0]) + (p3[0] - p2[0]) * (p1[1] - p3[1])
    if abs(den) < 1e-9:
        return

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            a = ((p2[1] - p3[1]) * (x - p3[0]) + (p3[0] - p2[0]) * (y - p3[1])) / den
            b = ((p3[1] - p1[1]) * (x - p3[0]) + (p1[0] - p3[0]) * (y - p3[1])) / den
            c = 1 - a - b
            if a < 0 or b < 0 or c < 0:
                continue

            z = a * p1[2] + b * p2[2] + c * p3[2]
            if z >= zbuf[y, x]:          
                continue
            zbuf[y, x] = z

            u = a * t1[0] + b * t2[0] + c * t3[0]
            v = a * t1[1] + b * t2[1] + c * t3[1]
            tx = min(int(u * (tw - 1)), tw - 1)
            ty = min(int((1 - v) * (th - 1)), th - 1)
            img[y, x] = tex[ty, tx]


class TexturePanel:
    def __init__(self, app, parent):
        self.app = app
        self.tex = make_checker()

        tk.Label(parent, text="Лаб. 9 · Пункт 2 — Текстурирование",
                 font=("Arial", 11, "bold"), bg="#f4f4f4").pack(pady=(12, 2))
        self.enabled = tk.BooleanVar(value=False)
        tk.Checkbutton(parent, text="Включить текстурирование",
                       variable=self.enabled, bg="#f4f4f4", anchor="w",
                       command=app._render).pack(fill=tk.X, padx=14)
        tk.Button(parent, text="Загрузить текстуру…", width=32,
                  command=self.load_texture).pack(padx=8, pady=2)

    def active(self):
        return self.enabled.get()

    def load_texture(self):
        path = filedialog.askopenfilename(
            filetypes=[("Картинки", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.tex = np.array(Image.open(path).convert("RGB"))
            self.app.log("Загружена текстура: " + path)
            self.app._render()

    def render(self, objects, cw, ch, cx, cy, scale, mode):
        zbuf = np.full((ch, cw), np.inf)
        img = np.full((ch, cw, 3), 255, dtype=np.uint8)

        vm = prj.view_matrix()
        to_viewer = -vm[2, :3]

        for poly in objects:
            for face in poly.faces:
                if np.dot(outward_normal(poly, face), to_viewer) <= 0:
                    continue

                pts = []
                for p in face.points(poly.vertices):
                    x, y, z = prj.project(p, mode, self.app.persp_distance)
                    pts.append((cx + x * scale, cy + y * scale, z))
                uvs = face_uvs(len(pts))

                for i in range(1, len(pts) - 1):
                    draw_triangle(pts[0], pts[i], pts[i + 1],
                                  uvs[0], uvs[i], uvs[i + 1],
                                  self.tex, zbuf, img)

        photo = ImageTk.PhotoImage(Image.fromarray(img))
        self.app.canvas.create_image(0, 0, anchor="nw", image=photo)
        self.app.canvas.image = photo