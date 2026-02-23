#!/usr/bin/env python3
"""
Smoke test: create an OpenGL 3.3 window, render a solid colour for
2 seconds, then exit.  Verifies that the GL stack works on this Jetson.
"""
import ctypes
import time

import glfw
import numpy as np
from OpenGL.GL import *
from OpenGL.GL import shaders as gl_shaders


VERT = """
#version 330 core
layout(location=0) in vec2 p;
void main(){ gl_Position = vec4(p, 0.0, 1.0); }
"""

FRAG = """
#version 330 core
out vec4 c;
uniform float t;
void main(){
    c = vec4(abs(sin(t)), abs(cos(t*0.7)), abs(sin(t*1.3)), 1.0);
}
"""


def main():
    if not glfw.init():
        print("GLFW init failed"); return 1

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    win = glfw.create_window(640, 480, "GL Test", None, None)
    if not win:
        glfw.terminate(); print("Window creation failed"); return 1

    glfw.make_context_current(win)
    print(f"OpenGL: {glGetString(GL_VERSION).decode()}")
    print(f"Renderer: {glGetString(GL_RENDERER).decode()}")

    prog = gl_shaders.compileProgram(
        gl_shaders.compileShader(VERT, GL_VERTEX_SHADER),
        gl_shaders.compileShader(FRAG, GL_FRAGMENT_SHADER),
    )

    verts = np.array([-1,-1, 1,-1, 1,1, -1,1], dtype=np.float32)
    idx = np.array([0,1,2, 2,3,0], dtype=np.uint32)
    vao = glGenVertexArrays(1)
    vbo, ebo = glGenBuffers(2)
    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)

    t0 = time.time()
    frames = 0
    duration = 3.0

    while not glfw.window_should_close(win) and (time.time()-t0) < duration:
        t = time.time() - t0
        glClear(GL_COLOR_BUFFER_BIT)
        glUseProgram(prog)
        glUniform1f(glGetUniformLocation(prog, "t"), t)
        glBindVertexArray(vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)
        glfw.swap_buffers(win)
        glfw.poll_events()
        frames += 1

    elapsed = time.time() - t0
    print(f"{frames} frames in {elapsed:.2f}s → {frames/elapsed:.1f} FPS")
    print("OpenGL test PASSED")

    glfw.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
