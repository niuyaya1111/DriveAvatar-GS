"""CesiumMan-specific glTF 2 loader, linear skinning, surface Gaussians."""

import json, struct, cv2, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp


class Body:
    def __init__(self, count=28000):
        raw = Path("weights/CesiumMan.glb").read_bytes()
        end = 20 + struct.unpack_from("<I", raw, 12)[0]
        g = json.loads(raw[20:end])
        buf = memoryview(raw)[end + 8 :]

        def data(i):
            b = g["bufferViews"][i]
            k = b.get("byteOffset", 0)
            return buf[k : k + b["byteLength"]]

        def array(i):
            a = g["accessors"][i]
            size = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1, "MAT4": 16}[a["type"]]
            dtype = {5123: "<u2", 5126: "<f4"}[a["componentType"]]
            return (
                np.frombuffer(
                    data(a["bufferView"]),
                    dtype,
                    count=a["count"] * size,
                    offset=a.get("byteOffset", 0),
                )
                .reshape(-1, size)
                .copy()
            )

        mesh = g["meshes"][0]["primitives"][0]
        attr = {k: array(i) for k, i in mesh["attributes"].items()}
        self.pos = np.c_[attr["POSITION"], np.ones(len(attr["POSITION"]))]
        self.joints = attr["JOINTS_0"]
        self.w = attr["WEIGHTS_0"]
        self.nodes = g["nodes"]
        skin = g["skins"][0]
        self.bones = skin["joints"]
        self.inv = (
            array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        )
        self.keys = []
        anim = g["animations"][0]
        for c in anim["channels"]:
            s = anim["samplers"][c["sampler"]]
            ts = array(s["input"]).ravel()
            values = array(s["output"])
            key = c["target"]["path"]
            if key == "rotation":
                values = Slerp(ts, Rotation.from_quat(values))
            self.keys.append((c["target"]["node"], key, ts, values))
        self.period = max(float(k[2][-1]) for k in self.keys)
        faces = array(mesh["indices"]).reshape(-1, 3)
        v = self.pos[faces, :3]
        areas = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
        rng = np.random.default_rng(2026)
        self.tri = faces[rng.choice(len(areas), count, p=areas / areas.sum())]
        self.bary = rng.dirichlet([1, 1, 1], count).astype("f")
        uv = self.sample(attr["TEXCOORD_0"])
        tex = cv2.imdecode(
            np.frombuffer(data(g["images"][0]["bufferView"]), np.uint8), 1
        )[:, :, ::-1]
        self.colors = (
            tex[
                (uv[:, 1] * tex.shape[0]).astype(int) % tex.shape[0],
                (uv[:, 0] * tex.shape[1]).astype(int) % tex.shape[1],
            ]
            / 255.0
        )
        self.height = np.ptp(self.pose(0)[:, 1])

    def sample(self, v):
        return np.einsum("ij,ijk->ik", self.bary, v[self.tri])

    def pose(self, t):
        nodes = [dict(n) for n in self.nodes]
        for i, k, ts, values in self.keys:
            u = np.clip(t % self.period, ts[0], ts[-1])
            if k == "rotation":
                val = values(u).as_quat()
            else:
                j = np.clip(ts.searchsorted(u), 1, len(ts) - 1)
                val = values[j - 1] + (values[j] - values[j - 1]) * (u - ts[j - 1]) / (
                    ts[j] - ts[j - 1]
                )
            nodes[i][k] = val
        world = {}

        def walk(i, parent):
            node = nodes[i]
            if "matrix" in node:
                m = np.array(node["matrix"]).reshape(4, 4).T
            else:
                m = np.eye(4)
                m[:3, :3] = Rotation.from_quat(
                    node.get("rotation", [0, 0, 0, 1])
                ).as_matrix() @ np.diag(node.get("scale", [1] * 3))
                m[:3, 3] = node.get("translation", [0] * 3)
            world[i] = parent @ m
            for j in node.get("children", []):
                walk(j, world[i])

        walk(0, np.eye(4))
        mat = np.stack([world[j] for j in self.bones]) @ self.inv
        blended = np.einsum("ij,ijkl->ikl", self.w, mat[self.joints])
        return np.einsum("ijk,ik->ij", blended, self.pos)[:, :3]

    def points(self, t):
        v = self.pose(t)
        v -= np.array([v[:, 0].mean(), v[:, 1].min(), v[:, 2].mean()])
        return self.sample(v) * (1.74 / self.height)


if __name__ == "__main__":
    b = Body()
    print(b.period, b.height, b.colors.mean(0))
    for t in [0, 0.2, 0.4, 0.6, 0.8]:
        p = b.points(t)
        print(t, p.min(0), p.max(0), p[p[:, 1] > 1.6].mean(0))
