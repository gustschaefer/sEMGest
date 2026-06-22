"""Main simulator application: pygame + OpenGL window with all visualization components."""

import sys
import time

import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
from pygame.locals import *

from simulator.config import SimConfig
from simulator.core.pipeline import GesturePipeline
from simulator.core.types import GestureResult
from simulator.data.gestures import GESTURE_NAMES, NUM_GESTURES, Gesture
from simulator.input.base import InputSource
from simulator.input.keyboard import KeyboardSource
from simulator.viz.emg_plot import EMGWaveformPlot
from simulator.viz.hand import Hand3DRenderer
from simulator.viz.hud import HUD
from simulator.viz.muscle_bars import MuscleActivationBars


class SimulatorApp:
    """Main application loop: reads input, runs pipeline, renders visualization."""

    def __init__(self, config: SimConfig, input_source: InputSource, mode: str = "synthetic",
                 headless: bool = False):
        self.config = config
        self.input_source = input_source
        self.mode = mode
        self.headless = headless

        self.pipeline = GesturePipeline(config)
        self.hand_renderer = Hand3DRenderer(config.transition_ms)

        # Layout
        self.width = config.window_width
        self.height = config.window_height
        self.hand_height = int(self.height * config.hand_viewport_pct)
        self.panel_height = self.height - self.hand_height

        # 2D components
        emg_width = int(self.width * 0.75)
        bars_width = self.width - emg_width
        self.emg_plot = EMGWaveformPlot(
            emg_width, self.panel_height,
            y_range=config.emg_plot_y_range,
        )

        # Use NinaPro channel names for 8ch, standard names for 4ch
        if config.n_channels > 4:
            from simulator.data.emg_profiles import NINAPRO_CHANNEL_NAMES
            ch_names = NINAPRO_CHANNEL_NAMES[:config.n_channels]
        else:
            from simulator.data.emg_profiles import CHANNEL_NAMES
            ch_names = CHANNEL_NAMES[:config.n_channels]
        self.muscle_bars = MuscleActivationBars(bars_width, self.panel_height, channel_names=ch_names)
        self.hud = HUD()

        self._running = False
        self._clock = None
        self._last_result = GestureResult()
        self._frame_count = 0
        self._mouse_dragging = False
        self._fps_timer = 0.0
        # Wall-clock instant of the last confident prediction (gesture or REST).
        # Used by the rest-fallback policy to drift the hand to REST when the
        # classifier hasn't been confident in any class for `rest_fallback_ms`.
        self._last_confident_time = time.perf_counter()

    def run(self):
        """Main loop."""
        if not self.headless:
            self._init_display()
        self.input_source.start()
        self._running = True
        self._clock = pygame.time.Clock()
        self._fps_timer = time.perf_counter()

        try:
            while self._running:
                dt = self._clock.tick(self.config.target_fps)
                self._handle_events()
                self._update(dt)
                if not self.headless:
                    self._render(dt)
                self._frame_count += 1
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def _init_display(self):
        """Initialize pygame + OpenGL display."""
        pygame.init()
        pygame.display.set_caption("EMG Gesture Simulator — Gêmeo Digital")

        # Set OpenGL attributes
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

        self._screen = pygame.display.set_mode(
            (self.width, self.height),
            DOUBLEBUF | OPENGL
        )

        self._setup_opengl()
        self.hand_renderer.init_gl()
        self.emg_plot.init()
        self.muscle_bars.init()
        self.hud.init()

    def _setup_opengl(self):
        """Configure OpenGL state for 3D rendering."""
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        # Light position and properties
        glLightfv(GL_LIGHT0, GL_POSITION, [2.0, 5.0, 5.0, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [0.5, 0.5, 0.5, 1.0])

        glClearColor(0.08, 0.08, 0.12, 1.0)

    def _handle_events(self):
        """Process pygame events."""
        for event in pygame.event.get():
            if event.type == QUIT:
                self._running = False
            elif event.type == MOUSEBUTTONDOWN and event.button == 1:
                self._mouse_dragging = True
            elif event.type == MOUSEBUTTONUP and event.button == 1:
                self._mouse_dragging = False
            elif event.type == MOUSEMOTION and self._mouse_dragging:
                dx, dy = event.rel
                self.hand_renderer.rotate(dx, dy)
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    self._running = False
                elif K_0 <= event.key <= K_6:
                    gesture_id = event.key - K_0
                    if gesture_id >= NUM_GESTURES:
                        continue
                    # Set gesture on keyboard source
                    if isinstance(self.input_source, KeyboardSource):
                        self.input_source.set_gesture(gesture_id)
                    # In demo/keyboard mode without EMG, set pose directly
                    if self.mode in ("keyboard", "demo") and not getattr(self.input_source, 'generate_emg', False):
                        self._last_result = GestureResult(
                            gesture_id=gesture_id,
                            gesture_name=GESTURE_NAMES.get(Gesture(gesture_id), "?"),
                            confidence=1.0,
                            latency_ms=0.0,
                            rms_per_channel=np.zeros(self.config.n_channels),
                        )
                        self.hand_renderer.set_gesture(Gesture(gesture_id))
            elif event.type == KEYUP:
                # Demo mode: release key → return to REST
                if self.mode == "demo" and K_0 <= event.key <= K_6:
                    self._last_result = GestureResult(
                        gesture_id=0,
                        gesture_name=GESTURE_NAMES.get(Gesture.REST, "Repouso"),
                        confidence=1.0,
                        latency_ms=0.0,
                        rms_per_channel=np.zeros(self.config.n_channels),
                    )
                    self.hand_renderer.set_gesture(Gesture.REST)

    def _update(self, dt_ms: float):
        """Read input, push through pipeline, classify."""
        # Demo mode: skip pipeline entirely, gesture is set by key events
        if self.mode == "demo":
            self.hand_renderer.update(dt_ms)
            return

        # Read samples from input source
        samples = self.input_source.read()
        if samples is not None:
            self.pipeline.push_samples(samples)

        # Classify — asymmetric thresholds: REST is easy to enter, active
        # gestures need high confidence.  After ``rest_fallback_ms`` without
        # any confident prediction, fall back to REST so the hand doesn't get
        # stuck on a stale gesture while the user relaxes.
        result = self.pipeline.classify()
        if result is not None:
            now = time.perf_counter()
            # End-to-end latency: capture (ADC sampling on the ESP32) →
            # prediction ready on the host.  Requires the source to expose
            # a clock map; HardwareSource does, others return None.
            if hasattr(self.input_source, 'host_time_of_capture') and \
               hasattr(self.input_source, 'last_capture_timestamp_us'):
                last_ts = self.input_source.last_capture_timestamp_us
                if last_ts is not None:
                    host_capture = self.input_source.host_time_of_capture(last_ts)
                    if host_capture is not None and result.predict_done_perf > 0:
                        result.latency_e2e_ms = (result.predict_done_perf - host_capture) * 1000.0
            is_rest = result.gesture_id == int(Gesture.REST)
            threshold = (
                self.config.rest_confidence_threshold if is_rest
                else self.config.gesture_confidence_threshold
            )

            if result.confidence >= threshold:
                # Confident prediction — commit it.
                self._last_result = result
                self.hand_renderer.set_gesture(Gesture(result.gesture_id))
                self._last_confident_time = now
            elif (now - self._last_confident_time) * 1000.0 >= self.config.rest_fallback_ms:
                # Idle too long — drift back to REST regardless of model output.
                result.gesture_id = int(Gesture.REST)
                result.gesture_name = GESTURE_NAMES.get(Gesture.REST, "Repouso")
                self._last_result = result
                self.hand_renderer.set_gesture(Gesture.REST)
                self._last_confident_time = now
            else:
                # Low confidence and not idle long enough yet — hold the last
                # committed gesture, but keep latency/features fresh.
                result.gesture_id = self._last_result.gesture_id
                result.gesture_name = self._last_result.gesture_name
                self._last_result = result

            if self.headless:
                self._print_headless(result)

        # Update hand pose interpolation
        self.hand_renderer.update(dt_ms)

        # Update FPS counter
        now = time.perf_counter()
        if now - self._fps_timer >= 1.0:
            fps = self._frame_count / (now - self._fps_timer)
            self.hud.set_fps(fps)
            self._frame_count = 0
            self._fps_timer = now

    def _render(self, dt_ms: float):
        """Render 3D viewport + 2D panel."""
        # --- 3D viewport (top portion) ---
        glViewport(0, self.panel_height, self.width, self.hand_height)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = self.width / self.hand_height
        gluPerspective(45, aspect, 0.1, 50.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # Enable 3D lighting
        glEnable(GL_LIGHTING)
        glEnable(GL_DEPTH_TEST)

        self.hand_renderer.render()

        # --- 2D panel (bottom portion) ---
        # Get waveform data
        waveform = self.pipeline.get_waveform_data(1000)

        # Draw EMG waveform
        emg_surface = self.emg_plot.draw(waveform)

        # Draw muscle bars
        bars_surface = self.muscle_bars.draw(self._last_result.rms_per_channel)

        # Create combined 2D surface
        panel_surface = pygame.Surface((self.width, self.panel_height))
        panel_surface.blit(emg_surface, (0, 0))
        panel_surface.blit(bars_surface, (self.emg_plot.width, 0))

        # Render 2D surface to OpenGL
        self._blit_surface_to_gl(panel_surface, 0, 0, self.width, self.panel_height)

        # --- HUD overlay (on top of 3D) ---
        hud_surface = pygame.Surface((self.width, self.hand_height), pygame.SRCALPHA)
        hud_surface.fill((0, 0, 0, 0))
        clf_name = getattr(self.pipeline.classifier, 'model_name', '')
        # Ground truth label from NinaPro source (if available)
        gt_name = ""
        if self.mode == "ninapro" and hasattr(self.input_source, 'current_label_name'):
            gt_name = self.input_source.current_label_name
        self.hud.draw(hud_surface, self._last_result, self.mode,
                       classifier_name=clf_name,
                       feature_set=self.config.feature_set,
                       ground_truth=gt_name)
        self._blit_surface_to_gl(hud_surface, 0, self.panel_height,
                                 self.width, self.hand_height, has_alpha=True)

        pygame.display.flip()

    def _blit_surface_to_gl(self, surface: pygame.Surface, x: int, y: int,
                            w: int, h: int, has_alpha: bool = False):
        """Render a pygame surface as an OpenGL textured quad."""
        # Switch to 2D orthographic projection
        glViewport(x, y, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(0, w, h, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)

        if has_alpha:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Create texture from surface
        if has_alpha:
            tex_data = pygame.image.tostring(surface, "RGBA", False)
            fmt = GL_RGBA
        else:
            tex_data = pygame.image.tostring(surface, "RGB", False)
            fmt = GL_RGB

        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, fmt, GL_UNSIGNED_BYTE, tex_data)

        glEnable(GL_TEXTURE_2D)
        glColor3f(1, 1, 1)

        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(0, 0)
        glTexCoord2f(1, 0); glVertex2f(w, 0)
        glTexCoord2f(1, 1); glVertex2f(w, h)
        glTexCoord2f(0, 1); glVertex2f(0, h)
        glEnd()

        glDisable(GL_TEXTURE_2D)
        glDeleteTextures([tex_id])

        if has_alpha:
            glDisable(GL_BLEND)

    def _print_headless(self, result: GestureResult):
        """Print classification results in headless mode."""
        if result.latency_e2e_ms > 0:
            lat = f"e2e={result.latency_e2e_ms:6.1f}ms inf={result.latency_ms:5.1f}ms"
        else:
            lat = f"lat={result.latency_ms:5.1f}ms"
        print(f"[{result.gesture_name:>18s}] "
              f"conf={result.confidence:.2f}  {lat}  "
              f"rms={result.rms_per_channel}")

    def _cleanup(self):
        self.input_source.stop()
        self.hand_renderer.cleanup()
        pygame.quit()
