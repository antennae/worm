#!/usr/bin/env python
"""Soft worm: a SOFA soft-body game prototype.

You are a soft FEM worm. You move only by using your own body:
  W / S        stretch / contract   (stretching makes you thinner)
  up / down    bend up / down
  A / D        hold to make the tail / head sticky (only sticks where it touches)
  R            restart level    Enter  next level (after finishing one)
  1-9          jump to a level  Esc    quit

Get your whole body past the green line.

Run:   ~/venv/bin/python worm.py [level number]
Tests: ~/venv/bin/python worm.py --verify            (headless: a scripted player finishes every level)
       ~/venv/bin/python worm.py --shot out.png [level number]     (out.gif records a clip)
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault("SOFA_ROOT", os.path.expanduser("~/workspace/sofa/build"))
sys.path.append(os.path.join(os.environ["SOFA_ROOT"], "lib/python3/site-packages"))

import Sofa  # noqa: E402
import Sofa.Core  # noqa: E402
import Sofa.Simulation  # noqa: E402
import SofaRuntime  # noqa: E402

# ----------------------------------------------------------------------------
# Body and level
# ----------------------------------------------------------------------------
NX, NY, NZ = 17, 4, 2            # grid nodes: 136; motion is confined to the x-y plane
LENGTH, THICK = 1.2, 0.2         # metres
START = np.array([-0.6, 0.03, -0.1])   # min corner of the body at rest
DT = 1.0 / 60.0
YOUNG, POISSON, DENSITY = 4.0e5, 0.45, 1000.0
T_AXIAL = 450.0                  # N per lengthwise fibre at full contract
T_SQUEEZE = 900.0                # N per crosswise fibre at full stretch
T_BEND = 500.0                   # N per fibre at full bend
DAMPING = 0.5                    # Rayleigh mass damping
MU = 0.6                         # friction of the non-sticky skin
GRIP_K = 2.0e5                   # N/m per sticky node
GRIP_RANGE = 0.035               # a node sticks if this close to a surface
END_SLICES = 2                   # how many node slices count as head / tail

HALF_W = 0.5                     # level half-width in z


def slab(x0, x1, top, bottom=-0.3):
    return (x0, bottom, -HALF_W, x1, top, HALF_W)


# One course for now; more levels go in this list. Boxes are (xmin, ymin, zmin, xmax, ymax, zmax); the course runs
# along +x and the worm starts lying on the ground with its head at x = 0.6.
# "solution" is what the scripted player does in --verify: a key cycle of (keys held, frames),
# or a list of (x, cycle) meaning "repeat this cycle while the tail is before x".
REACH_PULL = [("AW", 45), ("DS", 45)]
LIFT_REACH_PULL = [("AU", 25), ("AWU", 35), ("AW", 35), ("AWD", 10), ("DS", 50)]
LEVELS = [
    dict(name="Course", hint="Get your whole body past the green line.",
         boxes=[slab(-2, 1.4, 0.0), slab(1.4, 3.2, 0.18), slab(3.7, 10, 0.18),
                (5.6, 0.38, -HALF_W, 6.3, 0.9, HALF_W)], goal=6.5,
         solution=[(3.7, LIFT_REACH_PULL), (np.inf, [("", 30)] + REACH_PULL)]),   # letting go flattens the body
]
VOID_Y = -2.0
KEYS = dict(W=("stretch", 1.0), S=("stretch", -1.0), U=("bend_up", 1.0), N=("bend_up", -1.0),
            A=("grip_tail", True), D=("grip_head", True))


def nid(ix, iy, iz):
    return ix + NX * (iy + NY * iz)


def box_mesh(boxes):
    pos, tri = [], []
    for (x0, y0, z0, x1, y1, z1) in boxes:
        b = len(pos)
        pos += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)):
            tri += [(b + q[0], b + q[1], b + q[2]), (b + q[0], b + q[2], b + q[3])]
    return np.array(pos, float), np.array(tri, int)


def body_surface_quads():
    """Outward-facing quads of the grid hull, as node indices."""
    q = []
    for ix in range(NX - 1):
        for iz in range(NZ - 1):
            q.append((nid(ix, 0, iz), nid(ix + 1, 0, iz), nid(ix + 1, 0, iz + 1), nid(ix, 0, iz + 1)))
            q.append((nid(ix, NY - 1, iz), nid(ix, NY - 1, iz + 1), nid(ix + 1, NY - 1, iz + 1), nid(ix + 1, NY - 1, iz)))
        for iy in range(NY - 1):
            q.append((nid(ix, iy, 0), nid(ix, iy + 1, 0), nid(ix + 1, iy + 1, 0), nid(ix + 1, iy, 0)))
            q.append((nid(ix, iy, NZ - 1), nid(ix + 1, iy, NZ - 1), nid(ix + 1, iy + 1, NZ - 1), nid(ix, iy + 1, NZ - 1)))
    for iy in range(NY - 1):
        for iz in range(NZ - 1):
            q.append((nid(0, iy, iz), nid(0, iy, iz + 1), nid(0, iy + 1, iz + 1), nid(0, iy + 1, iz)))
            q.append((nid(NX - 1, iy, iz), nid(NX - 1, iy + 1, iz), nid(NX - 1, iy + 1, iz + 1), nid(NX - 1, iy, iz + 1)))
    return np.array(q, int)


def dist_to_boxes(p, boxes):
    """Distance from points p (n,3) to the nearest box (0 if inside)."""
    best = np.full(len(p), np.inf)
    for b in boxes:
        lo, hi = np.array(b[:3]), np.array(b[3:])
        d = np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0.0), axis=1)
        best = np.minimum(best, d)
    return best


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
class Worm:
    def __init__(self, level):
        self.level = level
        self.boxes = level["boxes"]
        SofaRuntime.importPlugin("Sofa.Component")
        self.quads = body_surface_quads()
        self.tail_nodes = np.array([nid(ix, iy, iz) for ix in range(END_SLICES)
                                    for iy in range(NY) for iz in range(NZ)])
        self.head_nodes = np.array([nid(NX - 1 - ix, iy, iz) for ix in range(END_SLICES)
                                    for iy in range(NY) for iz in range(NZ)])
        self.end_nodes = np.concatenate([self.tail_nodes, self.head_nodes])
        # fibres: one per (iy, iz) line, running tail to head
        self.fibres = np.array([[nid(ix, iy, iz) for ix in range(NX)]
                                for iy in range(NY) for iz in range(NZ)])
        self.fib_oy = np.array([iy - (NY - 1) / 2 for iy in range(NY) for iz in range(NZ)]) / ((NY - 1) / 2)
        # crosswise fibres: one per (ix, iz) column, running belly to back; end columns carry half
        self.vfibres = np.array([[nid(ix, iy, iz) for iy in range(NY)]
                                 for ix in range(NX) for iz in range(NZ)])
        self.vfib_w = np.array([0.5 if ix in (0, NX - 1) else 1.0 for ix in range(NX) for iz in range(NZ)])
        self.cmd = np.zeros(2)        # smoothed (stretch, bend_up)
        self.sticky = np.zeros(len(self.end_nodes), bool)
        self.build()

    def build(self):
        root = Sofa.Core.Node("root")
        self.root = root
        root.gravity = [0, -9.81, 0]
        root.dt = DT
        root.addObject("FreeMotionAnimationLoop")
        root.addObject("BlockGaussSeidelConstraintSolver", maxIterations=100, tolerance=1e-6)
        root.addObject("CollisionPipeline")
        root.addObject("BruteForceBroadPhase")
        root.addObject("BVHNarrowPhase")
        root.addObject("MinProximityIntersection", alarmDistance=0.03, contactDistance=0.012)
        root.addObject("CollisionResponse", response="FrictionContactConstraint", responseParams=f"mu={MU}")

        body = root.addChild("body")
        body.addObject("EulerImplicitSolver", rayleighMass=DAMPING, rayleighStiffness=0.05)
        body.addObject("SparseLDLSolver", name="ldl", template="CompressedRowSparseMatrixMat3x3")
        body.addObject("RegularGridTopology", name="grid", n=[NX, NY, NZ],
                       min=START.tolist(), max=(START + [LENGTH, THICK, THICK]).tolist())
        self.mo = body.addObject("MechanicalObject", name="dofs", position="@grid.position")
        body.addObject("UniformMass", totalMass=DENSITY * LENGTH * THICK * THICK)
        body.addObject("HexahedronFEMForceField", youngModulus=YOUNG, poissonRatio=POISSON, method="large")
        n = NX * NY * NZ
        self.muscle = body.addObject("ConstantForceField", name="muscle",
                                     indices=list(range(n)), forces=np.zeros((n, 3)).tolist())
        anchors = root.addChild("anchors")
        self.anchor_mo = anchors.addObject("MechanicalObject", name="mo", position=np.zeros((n, 3)).tolist())
        # One spring per node, in node order: RestShapeSpringsForceField::buildStiffnessMatrix
        # looks stiffness up by node id while addForce uses the spring's rank, so the two must match.
        self.grip = body.addObject("RestShapeSpringsForceField", name="grip",
                                   points=list(range(n)), external_rest_shape="@/anchors/mo",
                                   external_points=list(range(n)), stiffness=[0.0] * n)
        body.addObject("PartialFixedProjectiveConstraint", fixedDirections=[0, 0, 1], fixAll=True)
        body.addObject("LinearSolverConstraintCorrection", linearSolver="@ldl")

        col = body.addChild("collision")
        tris = np.concatenate([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        col.addObject("MeshTopology", position="@../grid.position", triangles=tris.tolist())
        col.addObject("MechanicalObject")
        col.addObject("TriangleCollisionModel")
        col.addObject("LineCollisionModel")
        col.addObject("PointCollisionModel")
        col.addObject("IdentityMapping")

        level = root.addChild("level")
        pos, tri = box_mesh(self.boxes)
        level.addObject("MeshTopology", position=pos.tolist(), triangles=tri.tolist())
        level.addObject("MechanicalObject")
        for m in ("TriangleCollisionModel", "LineCollisionModel", "PointCollisionModel"):
            level.addObject(m, moving=False, simulated=False)

        Sofa.Simulation.initRoot(root)

    def reset(self):
        Sofa.Simulation.reset(self.root)
        self.cmd[:] = 0
        self.sticky[:] = False
        with self.grip.stiffness.writeable() as k:
            k[:] = 0.0

    def positions(self):
        return np.array(self.mo.position.value)

    def step(self, stretch=0.0, bend_up=0.0, grip_tail=False, grip_head=False):
        """Inputs in [-1, 1]; grips are booleans. Advances one frame."""
        target = np.array([stretch, bend_up], float)
        self.cmd += (target - self.cmd) * min(1.0, DT / 0.12)
        x = self.positions()

        # Muscles only ever pull (a pushing fibre buckles the body into waves).
        # Contract and bend: lengthwise fibres. Stretch: crosswise fibres squeeze the body
        # thinner and, being nearly incompressible, it gets longer.
        f = np.zeros_like(x)
        for fib, tension in (
                (self.fibres, T_AXIAL * max(-self.cmd[0], 0.0) + 2 * T_BEND * np.maximum(self.cmd[1] * self.fib_oy, 0.0)),
                (self.vfibres, T_SQUEEZE * max(self.cmd[0], 0.0) * self.vfib_w)):
            seg = x[fib[:, 1:]] - x[fib[:, :-1]]
            seg /= np.linalg.norm(seg, axis=2, keepdims=True)
            pull = seg * tension[:, None, None]
            np.add.at(f, fib[:, :-1], pull)
            np.add.at(f, fib[:, 1:], -pull)
        with self.muscle.forces.writeable() as ff:
            ff[:] = f

        # sticky ends: a node sticks where it touches, for as long as its key is held
        nt = len(self.tail_nodes)
        want = np.concatenate([np.full(nt, grip_tail), np.full(len(self.head_nodes), grip_head)])
        xe = x[self.end_nodes]
        new = want & ~self.sticky & (dist_to_boxes(xe, self.boxes) < GRIP_RANGE)
        if new.any():
            with self.anchor_mo.position.writeable() as a:
                a[self.end_nodes[new]] = xe[new]
        self.sticky = (self.sticky | new) & want
        with self.grip.stiffness.writeable() as k:
            k[:] = 0.0
            k[self.end_nodes[self.sticky]] = GRIP_K

        Sofa.Simulation.animate(self.root, DT)

    def finished(self):
        return self.positions()[:, 0].min() > self.level["goal"]

    def lost(self):
        x = self.positions()
        return not np.abs(x).max() < 100 or x[:, 1].max() < VOID_Y

    def unload(self):
        Sofa.Simulation.unload(self.root)

    def tail_sticky(self):
        return self.sticky[:len(self.tail_nodes)].any()

    def head_sticky(self):
        return self.sticky[len(self.tail_nodes):].any()


def scripted(worm):
    """Endless generator of step() kwargs: the level's solution, cycle after cycle."""
    plan = worm.level["solution"]
    if isinstance(plan[0][0], str):
        plan = [(np.inf, plan)]
    while True:
        tail_x = worm.positions()[:, 0].min()
        cycle = next(c for limit, c in plan if tail_x < limit)
        for keys, frames in cycle:
            kw = {KEYS[k][0]: KEYS[k][1] for k in keys}
            for _ in range(frames):
                yield kw


def verify(max_seconds=120):
    ok = True
    for i, level in enumerate(LEVELS):
        w = Worm(level)
        player = scripted(w)
        t0 = time.perf_counter()
        result = "NOT FINISHED"
        for frame in range(int(max_seconds / DT)):
            w.step(**next(player))
            if w.lost():
                result = "FELL or diverged"
                break
            if w.finished():
                result = "finished"
                break
        el = time.perf_counter() - t0
        ok &= result == "finished"
        print(f"level {i + 1} {level['name']:8s} {result:16s} game time {(frame + 1) * DT:5.1f}s"
              f"   {(frame + 1) / el:4.0f} steps/s")
        w.unload()
    if not ok:
        sys.exit("FAIL")


# ----------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------
def play(start_level=0, shot=None):
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN, K_ESCAPE, K_r
    from OpenGL import GL, GLU

    pygame.init()
    W, H = 1280, 720
    pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Soft worm (SOFA)")
    font = pygame.font.SysFont("monospace", 18, bold=True)
    big = pygame.font.SysFont("monospace", 40, bold=True)
    clock = pygame.time.Clock()

    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glEnable(GL.GL_LIGHTING)
    GL.glEnable(GL.GL_LIGHT0)
    GL.glEnable(GL.GL_COLOR_MATERIAL)
    GL.glEnable(GL.GL_NORMALIZE)
    GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, 1)
    GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (0.45, 0.45, 0.45, 1))
    GL.glClearColor(0.55, 0.72, 0.85, 1)

    def load(index):
        nonlocal w, li, bv, bn, over, cam_x, won, player
        if w is not None:
            w.unload()
        li = index
        w = Worm(LEVELS[li])
        bpos, btri = box_mesh(w.boxes)
        bv = bpos[btri].reshape(-1, 3)
        bn = np.repeat(np.cross(bpos[btri[:, 1]] - bpos[btri[:, 0]], bpos[btri[:, 2]] - bpos[btri[:, 0]]), 3, axis=0)
        # triangles of blocks that hang over the course (12 per box): drawn see-through
        over = np.repeat([b[1] > 0.1 for b in w.boxes], 36)
        cam_x, won = 0.0, False
        player = scripted(w)

    w = li = bv = bn = over = player = None
    cam_x, won = 0.0, False
    load(start_level)
    tri = np.concatenate([w.quads[:, [0, 1, 2]], w.quads[:, [0, 2, 3]]])
    ix_of = np.arange(NX * NY * NZ) % NX
    tri_ix = np.tile(ix_of[w.quads].mean(axis=1), 2)
    edges = np.concatenate([w.quads[:, [0, 1]], w.quads[:, [1, 2]], w.quads[:, [2, 3]], w.quads[:, [3, 0]]])
    is_tail, is_head = tri_ix < END_SLICES - 0.4, tri_ix > NX - 1 - END_SLICES + 0.4
    frame = 0
    gif = []

    def draw_arrays(v, n, c=None):
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glVertexPointer(3, GL.GL_DOUBLE, 0, np.ascontiguousarray(v))
        GL.glNormalPointer(GL.GL_DOUBLE, 0, np.ascontiguousarray(n))
        if c is not None:
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glColorPointer(3, GL.GL_DOUBLE, 0, np.ascontiguousarray(c))
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(v))
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    def hud(lines):
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, W, 0, H, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        y = H - 12
        for text in lines:
            if not text:
                continue
            fnt = big if text.startswith("!") else font
            surf = fnt.render(text.lstrip("!"), True, (20, 20, 30))
            y -= surf.get_height() + 4
            GL.glWindowPos2i(12, y)
            GL.glDrawPixels(surf.get_width(), surf.get_height(), GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            pygame.image.tostring(surf, "RGBA", True))
        GL.glDisable(GL.GL_BLEND)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    while True:
        for e in pygame.event.get():
            if e.type == QUIT or (e.type == KEYDOWN and e.key == K_ESCAPE):
                pygame.quit()
                return
            if e.type == KEYDOWN and e.key == K_r:
                w.reset()
                won = False
            if e.type == KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and won and li + 1 < len(LEVELS):
                load(li + 1)
            if e.type == KEYDOWN and pygame.K_1 <= e.key <= pygame.K_9 and e.key - pygame.K_1 < len(LEVELS):
                load(e.key - pygame.K_1)
        k = pygame.key.get_pressed()
        if shot:
            inp = next(player)
        else:
            inp = dict(stretch=float(k[pygame.K_w]) - float(k[pygame.K_s]),
                       bend_up=float(k[pygame.K_UP]) - float(k[pygame.K_DOWN]),
                       grip_tail=bool(k[pygame.K_a]), grip_head=bool(k[pygame.K_d]))
        w.step(**inp)
        frame += 1
        x = w.positions()
        if w.lost():
            w.reset()
            x = w.positions()
        if w.finished():
            won = True
        goal = w.level["goal"]
        goal_y = max(b[4] for b in w.boxes if b[0] <= goal <= b[3] and b[1] < 0.1) + 0.01

        centre = x.mean(axis=0)
        cam_x += (centre[0] - cam_x) * 0.08
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(40, W / H, 0.1, 50)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GLU.gluLookAt(cam_x, 0.9, 4.2, cam_x, 0.3, 0, 0, 1, 0)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.3, 1.0, 0.6, 0.0))

        GL.glColor3f(0.78, 0.74, 0.66)
        draw_arrays(bv[~over], bn[~over])
        # goal line
        GL.glDisable(GL.GL_LIGHTING)
        GL.glColor3f(0.1, 0.7, 0.2)
        GL.glLineWidth(4)
        GL.glBegin(GL.GL_LINES)
        GL.glVertex3f(goal, goal_y, -HALF_W)
        GL.glVertex3f(goal, goal_y, HALF_W)
        GL.glEnd()
        GL.glEnable(GL.GL_LIGHTING)

        v = x[tri]
        nrm = np.repeat(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), 3, axis=0)
        col = np.tile(np.array([0.35, 0.75, 0.35]), (len(tri), 1))
        col[is_tail] = (0.2, 0.4, 1.0) if w.tail_sticky() else (0.55, 0.65, 0.85)
        col[is_head] = (1.0, 0.25, 0.1) if w.head_sticky() else (0.95, 0.7, 0.55)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1, 1)
        draw_arrays(v.reshape(-1, 3), nrm, np.repeat(col, 3, axis=0))
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        # element grid, so the squash and stretch can be read
        GL.glDisable(GL.GL_LIGHTING)
        GL.glColor3f(0.1, 0.3, 0.1)
        GL.glLineWidth(1.5)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glVertexPointer(3, GL.GL_DOUBLE, 0, np.ascontiguousarray(x[edges].reshape(-1, 3)))
        GL.glDrawArrays(GL.GL_LINES, 0, 2 * len(edges))
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnable(GL.GL_LIGHTING)

        if over.any():
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(False)
            GL.glColor4f(0.45, 0.4, 0.35, 0.45)
            draw_arrays(bv[over], bn[over])
            GL.glDepthMask(True)
            GL.glDisable(GL.GL_BLEND)

        last = li + 1 == len(LEVELS)
        many = len(LEVELS) > 1
        hud([(f"Level {li + 1}/{len(LEVELS)}: {w.level['name']}     " if many else "") + w.level["hint"],
             "W/S stretch/contract   up/down bend   A tail sticky   D head sticky   R restart"
             + ("   1-9 level" if many else ""),
             f"tail {'STUCK' if w.tail_sticky() else '-----'}   head {'STUCK' if w.head_sticky() else '-----'}"
             f"   {clock.get_fps():.0f} fps",
             ("!You made it.  R to play again." if last else "!Level done.  Enter for the next one.") if won else ""])
        if shot and shot.endswith(".gif"):       # record the scripted player, 20 frames a second
            if frame % 3 == 0:
                from PIL import Image
                px = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
                im = Image.frombytes("RGB", (W, H), px).transpose(Image.FLIP_TOP_BOTTOM)
                gif.append(im.resize((W // 2, H // 2)).quantize(64))
            if frame == 1800 or won:
                gif[0].save(shot, save_all=True, append_images=gif[1:], duration=50, loop=0)
                pygame.quit()
                return
        elif shot and (frame == 900 or won):
            px = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
            pygame.image.save(pygame.image.fromstring(px, (W, H), "RGB", True), shot)
            pygame.quit()
            return
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    numbers = [int(a) - 1 for a in sys.argv[1:] if a.isdigit()]
    first = numbers[0] if numbers else 0
    if not 0 <= first < len(LEVELS):
        sys.exit(f"level must be 1..{len(LEVELS)}")
    if "--verify" in sys.argv:
        verify()
    elif "--shot" in sys.argv:
        play(first, shot=sys.argv[sys.argv.index("--shot") + 1])
    else:
        play(first)
