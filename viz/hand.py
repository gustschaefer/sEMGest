"""3D hand renderer using OpenBionics DH kinematic model.

Anthropomorphic proportions from OpenBionics Prosthetic-Hands project.
Forward kinematics via 4x4 homogeneous transformation matrices.
Rendered with PyOpenGL legacy pipeline (gluCylinder/gluSphere).

Reference: https://github.com/OpenBionics/Prosthetic-Hands/tree/master/Kinematics
"""

import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from simulator.data.gestures import (
    Gesture, FINGER_NAMES, get_pose_array, get_abduction_array,
)

# ---------------------------------------------------------------------------
# 4x4 Homogeneous transform helpers
# ---------------------------------------------------------------------------

def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]], dtype=np.float64)

def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]], dtype=np.float64)

def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64)

def _trans(x, y, z):
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [x, y, z]
    return T

# ---------------------------------------------------------------------------
# Material presets
# ---------------------------------------------------------------------------

_MAT_SEGMENT = {"ad": (0.92, 0.92, 0.95, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0}

# Per-finger colors (bone segments)
FINGER_COLORS = {
    "thumb":  {"ad": (0.40, 0.60, 0.95, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0},  # Blue
    "index":  {"ad": (0.30, 0.78, 0.45, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0},  # Green
    "middle": {"ad": (0.92, 0.92, 0.95, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0},  # White
    "ring":   {"ad": (0.95, 0.70, 0.30, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0},  # Orange
    "pinky":  {"ad": (0.85, 0.35, 0.35, 1.0), "spec": (0.3,0.3,0.3,1.0), "shin": 50.0},  # Red
}

# RGB tuples for HUD colormap legend (matching the materials above)
FINGER_COLORS_RGB = {
    "thumb":  (102, 153, 242),
    "index":  (77, 199, 115),
    "middle": (235, 235, 242),
    "ring":   (242, 179, 77),
    "pinky":  (217, 89, 89),
}
_MAT_JOINT   = {"ad": (0.45, 0.45, 0.50, 1.0), "spec": (0.6,0.6,0.6,1.0), "shin": 80.0}
_MAT_FOREARM = {"ad": (0.82, 0.82, 0.85, 1.0), "spec": (0.2,0.2,0.2,1.0), "shin": 40.0}
_MAT_PALM    = {"ad": (0.88, 0.88, 0.92, 1.0), "spec": (0.25,0.25,0.25,1.0), "shin": 45.0}
_MAT_TIP     = {"ad": (0.60, 0.60, 0.65, 1.0), "spec": (0.4,0.4,0.4,1.0), "shin": 60.0}

def _apply_mat(m):
    glColor4f(*m["ad"])  # GL_COLOR_MATERIAL uses glColor for ambient+diffuse
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, m["spec"])
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, m["shin"])

# Polygon quality
_SPH_S, _SPH_T, _CYL_S = 18, 12, 14

# ---------------------------------------------------------------------------
# Hand3DRenderer
# ---------------------------------------------------------------------------

class Hand3DRenderer:
    """Robotic hand using OpenBionics anthropomorphic DH kinematics."""

    # --- Anthropomorphic proportions (OpenBionics) ---
    SCALE = 65.0            # mm → scene-unit divisor (higher = smaller hand)
    HL = 190.0              # hand length mm
    HB = 85.0               # hand breadth mm

    # Phalanx lengths as fraction of HL
    # Thumb: 2 phalanges (proximal, distal) — anatomically correct
    # Others: 3 phalanges (proximal, middle, distal)
    _PHALANX_F = {
        "thumb":  (0.280, 0.180),
        "index":  (0.245, 0.143, 0.097),
        "middle": (0.266, 0.170, 0.108),
        "ring":   (0.244, 0.165, 0.107),
        "pinky":  (0.204, 0.117, 0.093),
    }

    # Finger base (x_frac*HB, z_frac*HL) on palm top surface
    _BASE_F = {
        "index":  (-0.251, 0.447),
        "middle": ( 0.000, 0.446),
        "ring":   ( 0.206, 0.409),
        "pinky":  ( 0.402, 0.368),
        "thumb":  (-0.380, 0.100),
    }

    # Static splay angles (degrees, from OpenBionics)
    _SPLAY_DEG = {
        "index":  -14.2,
        "middle":   0.0,
        "ring":    14.3,
        "pinky":   11.5,
        "thumb":  -50.0,
    }

    BONE_R = 0.055
    JOINT_R = 0.075
    TIP_R = 0.055
    PALM_HALF_T = 0.12       # palm half-thickness (Y)
    FOREARM_R = 0.45
    FOREARM_L = 1.6

    def __init__(self, transition_ms: float = 200.0):
        self.transition_ms = transition_ms
        self._cur_flex = get_pose_array(Gesture.REST).astype(np.float64)
        self._tgt_flex = self._cur_flex.copy()
        self._cur_abd = get_abduction_array(Gesture.REST).astype(np.float64)
        self._tgt_abd = self._cur_abd.copy()
        self._progress = 1.0
        self._q = None

        # User-controlled rotation (arcball)
        self._rot_x = -90.0   # initial pitch (fingers up)
        self._rot_y = 0.0     # initial yaw
        self._rot_z = -10.0   # initial roll

        # Precompute constants in scene units
        hl = self.HL / self.SCALE
        hb = self.HB / self.SCALE
        self._phalanx = {
            f: np.array(fr) * hl for f, fr in self._PHALANX_F.items()
        }
        self._bases = {
            f: (xf * hb, zf * hl) for f, (xf, zf) in self._BASE_F.items()
        }

    # ------------------------------------------------------------------
    # GL lifecycle
    # ------------------------------------------------------------------

    def init_gl(self):
        self._q = gluNewQuadric()
        gluQuadricNormals(self._q, GLU_SMOOTH)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_NORMALIZE)

    def cleanup(self):
        if self._q:
            gluDeleteQuadric(self._q)
            self._q = None

    # ------------------------------------------------------------------
    # Gesture control + interpolation
    # ------------------------------------------------------------------

    def set_gesture(self, gesture: Gesture):
        nf = get_pose_array(gesture).astype(np.float64)
        na = get_abduction_array(gesture).astype(np.float64)
        if not (np.allclose(nf, self._tgt_flex, atol=0.5) and
                np.allclose(na, self._tgt_abd, atol=0.5)):
            self._tgt_flex = nf
            self._tgt_abd = na
            self._progress = 0.0

    def update(self, dt_ms: float):
        if self._progress >= 1.0:
            return
        self._progress = min(1.0, self._progress + dt_ms / self.transition_ms)
        t = self._progress * self._progress * (3 - 2 * self._progress)
        self._cur_flex = (1 - t) * self._cur_flex + t * self._tgt_flex
        self._cur_abd = (1 - t) * self._cur_abd + t * self._tgt_abd

    # ------------------------------------------------------------------
    # Forward kinematics
    # ------------------------------------------------------------------

    def _fk_finger(self, finger: str, flex_deg: np.ndarray, extra_splay: float = 0.0):
        """Compute joint positions via forward kinematics.

        Returns list of positions: 3 for thumb (base, mcp, tip), 4 for others.
        """
        bx, bz = self._bases[finger]
        lengths = self._phalanx[finger]
        splay = self._SPLAY_DEG[finger] + extra_splay

        T = _trans(bx, 0.0, bz)

        # Thumb gets an extra tilt to bring it out of the palm plane
        if finger == "thumb":
            T = T @ _rot_z(np.radians(-35))
            T = T @ _rot_y(np.radians(splay))
        else:
            T = T @ _rot_y(np.radians(splay))

        pts = [T[:3, 3].copy()]

        for angle_deg, length in zip(flex_deg, lengths):
            T = T @ _rot_x(np.radians(float(angle_deg)))
            T = T @ _trans(0, 0, length)
            pts.append(T[:3, 3].copy())

        return pts

    # ------------------------------------------------------------------
    # OpenGL drawing helpers
    # ------------------------------------------------------------------

    def _draw_bone(self, p1, p2, radius, mat=None):
        """Cylinder from p1 to p2."""
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-6:
            return
        dn = d / length
        z = np.array([0.0, 0.0, 1.0])
        dot = float(np.clip(np.dot(z, dn), -1, 1))
        angle = np.degrees(np.arccos(dot))
        axis = np.cross(z, dn)
        axis_len = np.linalg.norm(axis)

        _apply_mat(mat or _MAT_SEGMENT)
        glPushMatrix()
        glTranslatef(*p1)
        if axis_len > 1e-6:
            glRotatef(angle, *axis)
        elif dot < 0:
            glRotatef(180, 1, 0, 0)
        gluCylinder(self._q, radius, radius * 0.9, length, _CYL_S, 1)
        # Caps
        gluDisk(self._q, 0, radius, _CYL_S, 1)
        glTranslatef(0, 0, length)
        gluDisk(self._q, 0, radius * 0.9, _CYL_S, 1)
        glPopMatrix()

    def _draw_joint(self, pos, radius, mat=_MAT_JOINT):
        _apply_mat(mat)
        glPushMatrix()
        glTranslatef(*pos)
        gluSphere(self._q, radius, _SPH_S, _SPH_T)
        glPopMatrix()

    def _draw_palm(self):
        """Draw palm as an extruded polygon connecting finger bases."""
        _apply_mat(_MAT_PALM)
        hl = self.HL / self.SCALE
        hb = self.HB / self.SCALE
        ht = self.PALM_HALF_T

        # Outline vertices (XZ plane, Y=0)
        outline = [
            np.array([-0.30 * hb, 0, -0.02 * hl]),   # wrist-left
            np.array([self._bases["index"][0] - 0.05, 0, self._bases["index"][1]]),
            np.array([self._bases["middle"][0], 0, self._bases["middle"][1]]),
            np.array([self._bases["ring"][0], 0, self._bases["ring"][1]]),
            np.array([self._bases["pinky"][0] + 0.05, 0, self._bases["pinky"][1]]),
            np.array([0.38 * hb, 0, -0.02 * hl]),     # wrist-right
        ]

        center = np.mean(outline, axis=0)

        # Top face (Y = +ht)
        glNormal3f(0, 1, 0)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(center[0], ht, center[2])
        for v in outline:
            glVertex3f(v[0], ht, v[2])
        glVertex3f(outline[0][0], ht, outline[0][2])
        glEnd()

        # Bottom face (Y = -ht)
        glNormal3f(0, -1, 0)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(center[0], -ht, center[2])
        for v in reversed(outline):
            glVertex3f(v[0], -ht, v[2])
        glVertex3f(outline[-1][0], -ht, outline[-1][2])
        glEnd()

        # Side faces
        n = len(outline)
        glBegin(GL_QUADS)
        for i in range(n):
            j = (i + 1) % n
            v0, v1 = outline[i], outline[j]
            edge = v1 - v0
            normal = np.array([edge[2], 0, -edge[0]])
            nl = np.linalg.norm(normal)
            if nl > 1e-8:
                normal /= nl
            glNormal3f(*normal)
            glVertex3f(v0[0],  ht, v0[2])
            glVertex3f(v1[0],  ht, v1[2])
            glVertex3f(v1[0], -ht, v1[2])
            glVertex3f(v0[0], -ht, v0[2])
        glEnd()

    def _draw_forearm(self):
        """Forearm cylinder below the wrist."""
        _apply_mat(_MAT_FOREARM)
        glPushMatrix()
        glTranslatef(0, 0, 0)
        glRotatef(180, 1, 0, 0)
        gluCylinder(self._q, self.FOREARM_R, self.FOREARM_R * 0.85,
                    self.FOREARM_L, _CYL_S, 2)
        glTranslatef(0, 0, self.FOREARM_L)
        gluDisk(self._q, 0, self.FOREARM_R * 0.85, _CYL_S, 1)
        glPopMatrix()

        # Wrist joint ring
        _apply_mat(_MAT_JOINT)
        glPushMatrix()
        glTranslatef(0, 0, 0.02)
        glRotatef(180, 1, 0, 0)
        gluCylinder(self._q, self.FOREARM_R + 0.04, self.FOREARM_R + 0.04,
                    0.08, _CYL_S, 1)
        glPopMatrix()

    # ------------------------------------------------------------------
    # Main render
    # ------------------------------------------------------------------

    def rotate(self, dx: float, dy: float):
        """Apply mouse drag rotation. dx/dy in pixels."""
        sensitivity = 0.4
        self._rot_y += dx * sensitivity
        self._rot_x += dy * sensitivity

    def render(self):
        if self._q is None:
            self.init_gl()

        glPushMatrix()
        glTranslatef(0, -0.8, -7)
        glRotatef(self._rot_x, 1, 0, 0)
        glRotatef(self._rot_y, 0, 1, 0)
        glRotatef(self._rot_z, 0, 0, 1)

        self._draw_forearm()
        self._draw_palm()

        for i, finger in enumerate(FINGER_NAMES):
            flex = self._cur_flex[i]
            extra_splay = float(self._cur_abd[i])
            pts = self._fk_finger(finger, flex, extra_splay)
            finger_mat = FINGER_COLORS[finger]

            # Draw bones
            for j in range(len(pts) - 1):
                self._draw_bone(pts[j], pts[j + 1], self.BONE_R, mat=finger_mat)

            # Draw joints
            for j, pt in enumerate(pts[:-1]):
                self._draw_joint(pt, self.JOINT_R)

            # Fingertip
            self._draw_joint(pts[-1], self.TIP_R, mat=_MAT_TIP)

        glPopMatrix()
