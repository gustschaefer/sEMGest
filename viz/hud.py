"""HUD overlay: gesture name, confidence, latency, FPS with readable text."""

import pygame

from simulator.core.types import GestureResult


class HUD:
    """Draws text overlay on the 3D viewport with background panels for readability."""

    TEXT_COLOR = (230, 230, 245)
    SHADOW_COLOR = (0, 0, 0)
    PANEL_COLOR = (10, 10, 20, 160)
    PANEL_PAD = 8
    CONFIDENCE_COLORS = {
        "high": (46, 204, 113),    # green >80%
        "medium": (245, 166, 35),  # orange 50-80%
        "low": (231, 76, 60),      # red <50%
    }

    def __init__(self):
        self.font_large = None
        self.font_medium = None
        self.font_small = None
        self._initialized = False
        self._fps = 0.0

    def init(self):
        self.font_large = pygame.font.SysFont("monospace", 40, bold=True)
        self.font_medium = pygame.font.SysFont("monospace", 26)
        self.font_small = pygame.font.SysFont("monospace", 20)
        self._initialized = True

    def set_fps(self, fps: float):
        self._fps = fps

    def draw(self, surface: pygame.Surface, result: GestureResult, mode: str = "",
             classifier_name: str = "", feature_set: str = "",
             ground_truth: str = ""):
        """Draw HUD text with background panels on the given surface."""
        if not self._initialized:
            self.init()

        w = surface.get_width()
        h = surface.get_height()
        pad = self.PANEL_PAD

        # --- Confidence + Latency (top left) ---
        conf = result.confidence
        if conf >= 0.8:
            conf_color = self.CONFIDENCE_COLORS["high"]
        elif conf >= 0.5:
            conf_color = self.CONFIDENCE_COLORS["medium"]
        else:
            conf_color = self.CONFIDENCE_COLORS["low"]

        conf_text = f"Confianca: {conf:.1%}"
        if result.latency_e2e_ms > 0:
            # End-to-end (capture → prediction) plus the internal compute time
            # in parentheses.  e2e is what matters for the 300 ms budget cited
            # by Farrell et al. in cap-desenvolvimento.tex.
            lat_text = (
                f"Latencia: {result.latency_e2e_ms:5.1f}ms e2e  "
                f"({result.latency_ms:.1f}ms inf)"
            )
        else:
            lat_text = f"Latencia: {result.latency_ms:.1f}ms"

        cs = self.font_medium.render(conf_text, True, conf_color)
        ls = self.font_medium.render(lat_text, True, self.TEXT_COLOR)
        line_h = cs.get_height()

        # --- Gesture name (below confidence/latency) ---
        name_text = result.gesture_name
        name_surf = self.font_large.render(name_text, True, self.TEXT_COLOR)
        nw, nh = name_surf.get_size()

        # Panel covers all 3 lines: confidence, latency, gesture name
        pw = max(cs.get_width(), ls.get_width(), nw) + pad * 2
        ph = line_h * 2 + nh + 14 + pad
        sx, sy = 12, 12
        self._draw_panel(surface, sx - pad, sy - pad // 2, pw, ph)
        self._draw_text_at(surface, conf_text, self.font_medium, conf_color, sx, sy)
        self._draw_text_at(surface, lat_text, self.font_medium, self.TEXT_COLOR,
                           sx, sy + line_h + 4)
        self._draw_text_at(surface, name_text, self.font_large, self.TEXT_COLOR,
                           sx, sy + line_h * 2 + 12)

        # --- Ground truth (NinaPro mode) ---
        if ground_truth:
            is_correct = (ground_truth == result.gesture_name)
            gt_color = (46, 204, 113) if is_correct else (231, 76, 60)
            status = "OK" if is_correct else "ERRO"
            gt_text = f"Real: {ground_truth} [{status}]"
            gt_surf = self.font_medium.render(gt_text, True, gt_color)
            gt_y = sy + line_h * 2 + 12 + nh + 6
            self._draw_panel(surface, sx - pad, gt_y - 2,
                             gt_surf.get_width() + pad * 2, gt_surf.get_height() + 4)
            self._draw_text_at(surface, gt_text, self.font_medium, gt_color, sx, gt_y)

        # --- Mode + Classifier + FPS (top right) ---
        clf_label = classifier_name or mode
        feat_label = feature_set.upper() if feature_set else ""
        info_parts = [f"Modo: {mode}"]
        if clf_label and clf_label != mode:
            info_parts.append(clf_label)
        if feat_label:
            info_parts.append(feat_label)
        info_parts.append(f"FPS: {self._fps:.0f}")
        info_text = "  |  ".join(info_parts)
        info_surf = self.font_small.render(info_text, True, (150, 150, 170))
        iw = info_surf.get_width()
        ih = info_surf.get_height()
        ix = w - 12 - iw
        iy = 12
        self._draw_panel(surface, ix - pad, iy - pad // 2, iw + pad * 2, ih + pad)
        self._draw_text_at(surface, info_text, self.font_small, (150, 150, 170), ix, iy)

        # --- Finger colormap legend (bottom left) ---
        from simulator.viz.hand import FINGER_COLORS_RGB
        finger_labels = [
            ("Polegar", FINGER_COLORS_RGB["thumb"]),
            ("Indicador", FINGER_COLORS_RGB["index"]),
            ("Medio", FINGER_COLORS_RGB["middle"]),
            ("Anelar", FINGER_COLORS_RGB["ring"]),
            ("Minimo", FINGER_COLORS_RGB["pinky"]),
        ]
        legend_line_h = self.font_small.get_height()
        legend_h = len(finger_labels) * (legend_line_h + 2) + pad
        legend_w = 140
        lx, ly = 12, h - legend_h - 10
        self._draw_panel(surface, lx - pad, ly - pad // 2, legend_w, legend_h + pad)
        for idx, (label, color) in enumerate(finger_labels):
            row_y = ly + idx * (legend_line_h + 2)
            # Color dot
            pygame.draw.circle(surface, color, (lx + 6, row_y + legend_line_h // 2), 5)
            # Label
            self._draw_text_at(surface, label, self.font_small, (200, 200, 210),
                               lx + 18, row_y)

        # --- Instructions (bottom right) ---
        if mode == "demo":
            hint = "Segure 0-6 para gesto (solte = repouso)  |  ESC: sair"
        elif mode == "keyboard":
            hint = "Teclas 0-6: selecionar gesto  |  ESC: sair"
        else:
            hint = "ESC: sair"
        hint_surf = self.font_small.render(hint, True, (120, 120, 140))
        hw = hint_surf.get_width()
        hh = hint_surf.get_height()
        hx = w - 12 - hw
        hy = h - 35
        self._draw_panel(surface, hx - pad, hy - pad // 2, hw + pad * 2, hh + pad)
        self._draw_text_at(surface, hint, self.font_small, (120, 120, 140), hx, hy)

    def _draw_panel(self, surface, x, y, w, h):
        """Draw a semi-transparent dark panel for text contrast."""
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill(self.PANEL_COLOR)
        surface.blit(panel, (x, y))

    def _draw_text_at(self, surface, text, font, color, x, y):
        """Draw text with drop shadow."""
        shadow = font.render(text, True, self.SHADOW_COLOR)
        surface.blit(shadow, (x + 2, y + 2))
        rendered = font.render(text, True, color)
        surface.blit(rendered, (x, y))
