"""Muscle activation bars: per-channel RMS visualization. Supports 4 or 8 channels."""

import numpy as np
import pygame


class MuscleActivationBars:
    """Draws vertical bars showing RMS activation per EMG channel."""

    BAR_COLORS = [
        (66, 135, 245),
        (245, 166, 35),
        (46, 204, 113),
        (231, 76, 60),
        (155, 89, 182),
        (52, 152, 219),
        (241, 196, 15),
        (26, 188, 156),
    ]
    BG_COLOR = (25, 25, 35)
    BORDER_COLOR = (70, 70, 85)
    TEXT_COLOR = (180, 180, 200)

    def __init__(self, width: int, height: int, channel_names: list[str] | None = None):
        self.width = width
        self.height = height
        self.channel_names = channel_names
        self.surface = pygame.Surface((width, height))
        self.font = None
        self._smoothed_rms: np.ndarray | None = None
        self._initialized = False

    def init(self):
        self.font = pygame.font.SysFont("monospace", 12)
        self._initialized = True

    def draw(self, rms_values: np.ndarray, alpha: float = 0.3) -> pygame.Surface:
        """Draw activation bars. rms_values shape: (n_channels,)."""
        if not self._initialized:
            self.init()

        n = len(rms_values)
        if n == 0:
            self.surface.fill(self.BG_COLOR)
            return self.surface

        if self._smoothed_rms is None or len(self._smoothed_rms) != n:
            self._smoothed_rms = np.zeros(n, dtype=np.float32)

        self._smoothed_rms = alpha * rms_values + (1 - alpha) * self._smoothed_rms
        self.surface.fill(self.BG_COLOR)

        bar_width = (self.width - 20) // n
        margin = 10
        max_height = self.height - 30

        for i in range(n):
            x = margin + i * bar_width + 5
            w = bar_width - 10

            level = min(1.0, max(0.0, float(self._smoothed_rms[i]) * 3))
            h = int(level * max_height)
            y = self.height - 15 - h

            pygame.draw.rect(self.surface, self.BORDER_COLOR,
                             (x, self.height - 15 - max_height, w, max_height), 1)
            if h > 0:
                color = self.BAR_COLORS[i % len(self.BAR_COLORS)]
                pygame.draw.rect(self.surface, color, (x, y, w, h))

            # Label: use channel names if provided, else "Ch{n}"
            if self.channel_names and i < len(self.channel_names):
                lbl = self.channel_names[i]
                # Truncate long names to fit bar width
                if self.font.size(lbl)[0] > w:
                    lbl = f"Ch{i+1}"
            else:
                lbl = f"Ch{i+1}"
            label = self.font.render(lbl, True, self.TEXT_COLOR)
            lx = x + (w - label.get_width()) // 2
            self.surface.blit(label, (lx, self.height - 14))

        return self.surface
