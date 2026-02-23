"""
OpenGL renderer that warps ZED camera imagery through the calibration LUT
and displays it on the projector (or a preview window).
"""
import ctypes

import glfw
import numpy as np
from OpenGL.GL import *
from OpenGL.GL import shaders as gl_shaders

from config import Render, Projector


class WarpRenderer:
    def __init__(self, lut_path, windowed=None):
        """
        Parameters
        ----------
        lut_path  : path to calibration LUT (.npy)
        windowed  : override Render.WINDOWED_PREVIEW
        """
        self.windowed = windowed if windowed is not None else Render.WINDOWED_PREVIEW

        # Load LUT
        self.lut = np.load(lut_path).astype(np.float32)
        self.proj_h, self.proj_w = self.lut.shape[:2]
        print(f"LUT loaded: {self.proj_w}x{self.proj_h}")

        self._init_window()
        self._init_shaders()
        self._init_textures()
        self._init_quad()

    # ── Window ───────────────────────────────────────────────────────
    def _init_window(self):
        if not glfw.init():
            raise RuntimeError("GLFW init failed")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

        if self.windowed:
            w, h = Render.PREVIEW_WIDTH, Render.PREVIEW_HEIGHT
            monitor = None
        else:
            w, h = Projector.WIDTH, Projector.HEIGHT
            monitors = glfw.get_monitors()
            monitor = (monitors[Projector.DISPLAY_ID]
                       if len(monitors) > Projector.DISPLAY_ID else None)
            if monitor is None:
                print("Projector not found — using windowed preview")
                w, h = Render.PREVIEW_WIDTH, Render.PREVIEW_HEIGHT

        self.win = glfw.create_window(w, h, "Projection Mapping", monitor, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Window creation failed")

        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        glViewport(0, 0, w, h)
        self.win_w, self.win_h = w, h

    # ── Shaders ──────────────────────────────────────────────────────
    def _init_shaders(self):
        with open(Render.VERTEX_SHADER) as f:
            vs = f.read()
        with open(Render.FRAGMENT_SHADER) as f:
            fs = f.read()

        self.program = gl_shaders.compileProgram(
            gl_shaders.compileShader(vs, GL_VERTEX_SHADER),
            gl_shaders.compileShader(fs, GL_FRAGMENT_SHADER),
        )

        # Cache uniform locations (avoid per-frame GPU queries)
        glUseProgram(self.program)
        self.loc_zed = glGetUniformLocation(self.program, "zedTexture")
        self.loc_lut = glGetUniformLocation(self.program, "lutTexture")
        self.loc_mask = glGetUniformLocation(self.program, "maskTexture")
        self.loc_use_mask = glGetUniformLocation(self.program, "useMask")

    # ── Textures ─────────────────────────────────────────────────────
    def _init_textures(self):
        self.tex_zed, self.tex_lut, self.tex_mask = glGenTextures(3)

        for tex in (self.tex_zed, self.tex_lut, self.tex_mask):
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        # Upload static LUT
        glBindTexture(GL_TEXTURE_2D, self.tex_lut)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F,
                     self.proj_w, self.proj_h, 0,
                     GL_RG, GL_FLOAT, self.lut)

    # ── Fullscreen quad ──────────────────────────────────────────────
    def _init_quad(self):
        verts = np.array([
            # x     y      u    v
            -1.0, -1.0,   0.0, 0.0,
             1.0, -1.0,   1.0, 0.0,
             1.0,  1.0,   1.0, 1.0,
            -1.0,  1.0,   0.0, 1.0,
        ], dtype=np.float32)
        idx = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)

        self.vao = glGenVertexArrays(1)
        vbo, ebo = glGenBuffers(2)

        glBindVertexArray(self.vao)

        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

    # ── Render one frame ─────────────────────────────────────────────
    def render(self, rgb, mask=None):
        """
        Warp *rgb* through the LUT and display.

        Parameters
        ----------
        rgb  : uint8 (H, W, 3) RGB from ZED
        mask : uint8 (H, W) optional depth/seg mask (255 = project)

        Returns False when the window is closed.
        """
        if glfw.window_should_close(self.win):
            return False

        glClear(GL_COLOR_BUFFER_BIT)
        glUseProgram(self.program)

        # ZED texture (unit 0) - Y-flip handled in shader
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.tex_zed)
        rgb_cont = np.ascontiguousarray(rgb)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB,
                     rgb.shape[1], rgb.shape[0], 0,
                     GL_RGB, GL_UNSIGNED_BYTE, rgb_cont)

        # LUT texture (unit 1)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.tex_lut)

        # Mask texture (unit 2)
        use_mask = 0
        if mask is not None:
            glActiveTexture(GL_TEXTURE2)
            glBindTexture(GL_TEXTURE_2D, self.tex_mask)
            mask_cont = np.ascontiguousarray(mask)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RED,
                         mask.shape[1], mask.shape[0], 0,
                         GL_RED, GL_UNSIGNED_BYTE, mask_cont)
            use_mask = 1

        # Uniforms (using cached locations)
        glUniform1i(self.loc_zed, 0)
        glUniform1i(self.loc_lut, 1)
        glUniform1i(self.loc_mask, 2)
        glUniform1i(self.loc_use_mask, use_mask)

        # Draw
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

        glfw.swap_buffers(self.win)
        glfw.poll_events()
        return True

    def close(self):
        glfw.terminate()
        print("Renderer closed")
