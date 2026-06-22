"""Scrolling EMG waveform display using pygame 2D. Supports 4 or 8 channels."""

import numpy as np
import pygame


class EMGWaveformPlot:
    """Draws scrolling EMG waveform channels on a pygame surface."""

    COLORS = [
        (66, 135, 245),    # Ch1 - Blue
        (245, 166, 35),    # Ch2 - Orange
        (46, 204, 113),    # Ch3 - Green
        (231, 76, 60),     # Ch4 - Red
        (155, 89, 182),    # Ch5 - Purple
        (52, 152, 219),    # Ch6 - Sky blue
        (241, 196, 15),    # Ch7 - Yellow
        (26, 188, 156),    # Ch8 - Teal
    ]
    BG_COLOR = (25, 25, 35)
    GRID_COLOR = (50, 50, 65)
    LABEL_COLOR = (140, 140, 160)

    def __init__(self, width: int, height: int, n_display_samples: int = 1000,
                 y_range: float | None = None):
        """
        Parameters
        ----------
        y_range : float, optional
            Fixed amplitude shown by the band (signal mapped to ±``y_range``).
            With a fixed scale the visual distinction between rest (small
            wiggles near baseline) and active contraction (line near the band
            edges) is preserved between frames.  ``None`` reverts to the
            legacy per-frame auto-scaling.
        """
        self.width = width
        self.height = height
        self.n_display_samples = n_display_samples
        self.y_range = y_range
        self.surface = pygame.Surface((width, height))
        self.font = None
        self._initialized = False

    def init(self):
        self.font = pygame.font.SysFont("monospace", 14)
        self._initialized = True

    def draw(self, waveform_data: np.ndarray) -> pygame.Surface:
        """Draw waveform data. waveform_data shape: (n_channels, n_samples)."""
        if not self._initialized:
            self.init()

        self.surface.fill(self.BG_COLOR)

        n_channels = waveform_data.shape[0]
        if n_channels == 0:
            return self.surface

        ch_height = self.height // n_channels
        margin_left = 10
        plot_width = self.width - margin_left - 10

        for ch in range(n_channels):
            y_offset = ch * ch_height
            y_center = y_offset + ch_height // 2
            color = self.COLORS[ch % len(self.COLORS)]

            pygame.draw.line(self.surface, self.GRID_COLOR,
                             (margin_left, y_center), (self.width - 10, y_center), 1)
            if ch > 0:
                pygame.draw.line(self.surface, self.GRID_COLOR,
                                 (0, y_offset), (self.width, y_offset), 1)

            label = self.font.render(f"Ch{ch+1}", True, self.LABEL_COLOR)
            self.surface.blit(label, (2, y_offset + 2))

            data = waveform_data[ch]
            n_samples = len(data)
            if n_samples < 2:
                continue

            if self.y_range is not None and self.y_range > 0:
                # Fixed scale: ±y_range maps to ±40 % of the band height.
                # Values beyond are clipped to the band edge so rest reads as
                # a small wiggle and contraction visibly reaches the top.
                scale = (ch_height * 0.4) / self.y_range
                # Optional ±half-scale ticks for orientation.
                tick_y = ch_height * 0.2
                pygame.draw.line(
                    self.surface, self.GRID_COLOR,
                    (margin_left, int(y_center - tick_y)),
                    (margin_left + 4, int(y_center - tick_y)), 1,
                )
                pygame.draw.line(
                    self.surface, self.GRID_COLOR,
                    (margin_left, int(y_center + tick_y)),
                    (margin_left + 4, int(y_center + tick_y)), 1,
                )
            else:
                # Auto-scale per frame (legacy behaviour).
                max_amp = max(np.max(np.abs(data)), 0.01)
                scale = (ch_height * 0.4) / max_amp

            points = []
            x_step = plot_width / max(n_samples - 1, 1)
            for i in range(n_samples):
                x = margin_left + i * x_step
                y = y_center - data[i] * scale
                y = max(y_offset + 2, min(y_offset + ch_height - 2, y))
                points.append((x, y))

            if len(points) > 1:
                pygame.draw.lines(self.surface, color, False, points, 1)

        # Show the scale legend in the bottom-right corner when fixed.
        if self.y_range is not None and self.y_range > 0:
            legend = self.font.render(
                f"y: ±{self.y_range:g}", True, self.LABEL_COLOR,
            )
            self.surface.blit(legend, (self.width - legend.get_width() - 6,
                                       self.height - legend.get_height() - 4))

        return self.surface
