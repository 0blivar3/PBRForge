from __future__ import annotations

from pathlib import Path
import ctypes
import math
import numpy as np
from PIL import Image

from PySide6.QtCore import Qt
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QComboBox, QSlider, QHBoxLayout, QFormLayout
from OpenGL import GL
from OpenGL.GL import shaders

from preview.mesh import create_mesh


SHADER_DIR = Path(__file__).with_name("shaders")


def _perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2)
    return np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,(far+near)/(near-far),-1],
                     [0,0,(2*far*near)/(near-far),0]], dtype=np.float32)


def _look_at(eye, target, up):
    f = target-eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0,:3],m[1,:3],m[2,:3] = s,u,-f
    m[:3,3] = -m[:3,:3] @ eye
    return m


class PBRGLView(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)
        self.mesh_name = "sphere"
        self.maps = {}
        self.textures = {}
        self.vao = self.vbo = self.program = None
        self.count = 0
        self.yaw, self.pitch, self.distance = 35.0, 18.0, 2.8
        self.target = np.zeros(3, dtype=np.float32)
        self.last_pos = None
        self.tiling, self.normal_strength = 1.0, 1.0
        self.normal_y_sign = 1.0
        self.roughness, self.metallic, self.ao_intensity, self.opacity = .55, 0.0, 1.0, 1.0
        self.light_intensity, self.display_mode = 3.0, 0
        self.gl_error = ""
        self._texture_signature = None

    def set_material(self, maps: dict, albedo=None):
        new_maps = dict(maps)
        if albedo is not None:
            new_maps["albedo"] = albedo
        signature = tuple(
            (key, id(value), getattr(value, "shape", None), getattr(value, "dtype", None))
            for key, value in sorted(new_maps.items())
            if key in ("albedo", "normal", "roughness", "metallic", "ao")
        )
        changed = signature != self._texture_signature
        self.maps = new_maps
        self._texture_signature = signature
        if changed and self.isValid() and self.program is not None:
            try:
                self.gl_error = ""
                self.makeCurrent()
                self._upload_textures()
            except Exception as exc:
                self.gl_error = str(exc)
                panel = self.parent()
                if panel is not None and hasattr(panel, "error_label"):
                    panel.error_label.setText("Could not update material textures: " + self.gl_error)
            finally:
                self.doneCurrent()
        self.update()

    def set_mesh(self, name):
        self.mesh_name = name.lower()
        if self.isValid() and self.program is not None:
            try:
                self.gl_error = ""
                self.makeCurrent()
                self._upload_mesh()
            except Exception as exc:
                self.gl_error = str(exc)
                panel = self.parent()
                if panel is not None and hasattr(panel, "error_label"):
                    panel.error_label.setText("Could not update preview model: " + self.gl_error)
            finally:
                self.doneCurrent()
        self.update()

    def initializeGL(self):
        self.gl_error = ""
        try:
            if self.context() is not None:
                self.context().aboutToBeDestroyed.connect(self.cleanup)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glCullFace(GL.GL_BACK)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            vertex = (SHADER_DIR / "pbr.vert").read_text(encoding="utf-8")
            fragment = (SHADER_DIR / "pbr.frag").read_text(encoding="utf-8")
            self.program = shaders.compileProgram(shaders.compileShader(vertex, GL.GL_VERTEX_SHADER),
                                                   shaders.compileShader(fragment, GL.GL_FRAGMENT_SHADER))
            self._upload_mesh()
            self._upload_textures()
        except Exception as exc:
            self.gl_error = str(exc)
            panel = self.parent()
            if panel is not None and hasattr(panel, "error_label"):
                panel.error_label.setText("OpenGL preview unavailable: " + self.gl_error)
            self.update()

    def _upload_mesh(self):
        data = create_mesh(self.mesh_name)
        if self.vao is None:
            self.vao = GL.glGenVertexArrays(1)
            self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
        stride = data.shape[1] * 4
        for location, size, offset in ((0,3,0),(1,3,12),(2,2,24),(3,4,32)):
            GL.glEnableVertexAttribArray(location)
            GL.glVertexAttribPointer(location,size,GL.GL_FLOAT,GL.GL_FALSE,stride,ctypes.c_void_p(offset))
        GL.glBindVertexArray(0)
        self.count = len(data)

    @staticmethod
    def _as_rgba(array):
        arr = np.asarray(array)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected a non-empty texture; got {arr.shape}")
        if arr.shape[2] not in (1, 3, 4):
            raise ValueError(f"Expected grayscale, RGB or RGBA texture; got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
            raise ValueError("Material texture contains invalid numeric values")
        if arr.dtype == np.uint16:
            arr = np.rint(arr.astype(np.float32) / 257.0)
        elif np.issubdtype(arr.dtype, np.floating) and (arr.size == 0 or float(arr.max()) <= 1.0):
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        if arr.shape[2] == 3:
            arr = np.concatenate((arr, np.full((*arr.shape[:2], 1), 255, dtype=arr.dtype)), axis=2)
        return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))

    def _upload_textures(self):
        if self.program is None:
            return
        for key in ("albedo","normal","roughness","metallic","ao"):
            old = self.textures.pop(key,None)
            if old:
                GL.glDeleteTextures([old])
            arr = self.maps.get(key)
            if arr is None and key == "albedo":
                arr = np.full((2,2,3),180,dtype=np.uint8)
            if arr is None:
                continue
            rgba = self._as_rgba(arr)
            h, w = rgba.shape[:2]
            max_size = min(4096, int(GL.glGetIntegerv(GL.GL_MAX_TEXTURE_SIZE)))
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                size = (max(1, round(w * scale)), max(1, round(h * scale)))
                rgba = np.asarray(Image.fromarray(rgba).resize(size, Image.Resampling.LANCZOS))
                h, w = rgba.shape[:2]
            tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D,tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT,1)
            internal_format = GL.GL_SRGB8_ALPHA8 if key == "albedo" else GL.GL_RGBA8
            GL.glTexImage2D(GL.GL_TEXTURE_2D,0,internal_format,w,h,0,GL.GL_RGBA,GL.GL_UNSIGNED_BYTE,rgba)
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MIN_FILTER,GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MAG_FILTER,GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_WRAP_S,GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_WRAP_T,GL.GL_REPEAT)
            self.textures[key] = tex
        GL.glBindTexture(GL.GL_TEXTURE_2D,0)

    def resizeGL(self,w,h):
        GL.glViewport(0,0,max(1,w),max(1,h))

    def _uniform(self,name,value):
        loc=GL.glGetUniformLocation(self.program,name)
        if loc < 0:return
        if isinstance(value,(int,np.integer)): GL.glUniform1i(loc,int(value))
        elif isinstance(value,(float,np.floating)): GL.glUniform1f(loc,float(value))
        elif len(value)==3: GL.glUniform3f(loc,*[float(x) for x in value])
        else: GL.glUniformMatrix4fv(loc,1,GL.GL_TRUE,np.asarray(value,dtype=np.float32))

    def paintGL(self):
        try:
            self._paint_scene()
        except Exception as exc:
            self.gl_error = str(exc)
            panel = self.parent()
            if panel is not None and hasattr(panel, "error_label"):
                panel.error_label.setText("3D rendering failed: " + self.gl_error)

    def _paint_scene(self):
        GL.glClearColor(.075,.085,.105,1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT|GL.GL_DEPTH_BUFFER_BIT)
        if self.program is None or self.gl_error:
            return
        aspect=max(1,self.width())/max(1,self.height())
        yaw,pitch=math.radians(self.yaw),math.radians(self.pitch)
        offset=np.array([self.distance*math.cos(pitch)*math.sin(yaw),
                         self.distance*math.sin(pitch),
                         self.distance*math.cos(pitch)*math.cos(yaw)],dtype=np.float32)
        eye=self.target+offset
        view=_look_at(eye,self.target,np.array([0,1,0],dtype=np.float32))
        projection=_perspective(45,aspect,.05,100)
        model=np.eye(4,dtype=np.float32)
        GL.glUseProgram(self.program)
        self._uniform("uMVP",projection@view@model)
        self._uniform("uModel",model)
        self._uniform("uCameraPosition",eye)
        self._uniform("uLightDirection",(0.45,-1.0,-0.55))
        self._uniform("uLightColor",(self.light_intensity,)*3)
        self._uniform("uAmbientColor",(.16,.17,.20))
        self._uniform("uTiling",self.tiling)
        self._uniform("uNormalStrength",self.normal_strength)
        self._uniform("uNormalYSign",self.normal_y_sign)
        self._uniform("uRoughnessValue",self.roughness)
        self._uniform("uMetallicValue",self.metallic)
        self._uniform("uAOIntensity",self.ao_intensity)
        self._uniform("uOpacity",self.opacity)
        self._uniform("uDisplayMode",self.display_mode)
        bindings=(("albedo","uAlbedo"),("normal","uNormal"),("roughness","uRoughness"),
                  ("metallic","uMetallic"),("ao","uAO"))
        for unit,(key,sampler) in enumerate(bindings):
            GL.glActiveTexture(GL.GL_TEXTURE0+unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D,self.textures.get(key,0))
            self._uniform(sampler,unit)
        flags=(("normal","uHasNormal"),("roughness","uHasRoughness"),
               ("metallic","uHasMetallic"),("ao","uHasAO"))
        for key,uniform in flags:
            self._uniform(uniform,int(key in self.textures))
        albedo=self.maps.get("albedo")
        has_alpha=bool(albedo is not None and np.asarray(albedo).ndim==3
                       and np.asarray(albedo).shape[2]==4)
        self._uniform("uHasAlpha",int(has_alpha))
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES,0,self.count)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def mousePressEvent(self,event):
        self.last_pos=event.position().toPoint()
    def mouseMoveEvent(self,event):
        if self.last_pos is None:
            return
        point=event.position().toPoint()
        delta=point-self.last_pos
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw+=delta.x()*.55
            self.pitch=max(-89,min(89,self.pitch+delta.y()*.55))
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            yaw,pitch=math.radians(self.yaw),math.radians(self.pitch)
            right=np.array([math.cos(yaw),0,-math.sin(yaw)],dtype=np.float32)
            up=np.array([-math.sin(pitch)*math.sin(yaw),math.cos(pitch),-math.sin(pitch)*math.cos(yaw)],dtype=np.float32)
            self.target += (-delta.x()*right+delta.y()*up)*(self.distance*.0025)
        self.last_pos=point
        self.update()
    def mouseReleaseEvent(self,event):
        self.last_pos=None
    def wheelEvent(self,event):
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        self.distance=max(1.2,min(10,self.distance*(.88 if delta>0 else 1.14)))
        self.update()
    def reset_camera(self):
        self.yaw,self.pitch,self.distance=35.0,18.0,2.8
        self.target=np.zeros(3,dtype=np.float32)
        self.update()
    def cleanup(self):
        if not self.isValid():
            return
        try:
            self.makeCurrent()
            for texture in self.textures.values():
                GL.glDeleteTextures([texture])
            self.textures.clear()
            if self.vbo:
                GL.glDeleteBuffers(1, [self.vbo])
            if self.vao:
                GL.glDeleteVertexArrays(1, [self.vao])
            if self.program:
                GL.glDeleteProgram(self.program)
        except Exception as exc:
            self.gl_error = str(exc)
        finally:
            self.textures.clear()
            self.vbo = self.vao = self.program = None
            try:
                self.doneCurrent()
            except Exception:
                pass


class PBRPreviewPanel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        layout=QVBoxLayout(self)
        controls=QHBoxLayout()
        self.mesh_combo=QComboBox(); self.mesh_combo.addItems(["Sphere","Plane","Cube","Cylinder","Torus"])
        self.mesh_combo.currentTextChanged.connect(lambda s:self.view.set_mesh(s.lower()))
        controls.addWidget(QLabel("Model")); controls.addWidget(self.mesh_combo)
        self.mode_combo=QComboBox(); self.mode_combo.addItems(["Lit","Roughness","Metallic","AO","Normal"])
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        controls.addWidget(QLabel("View")); controls.addWidget(self.mode_combo)
        reset=QComboBox(); reset.addItems(["LMB orbit · RMB/MMB pan · wheel zoom","Reset camera"])
        reset.activated.connect(lambda i:self.view.reset_camera() if i==1 else None)
        controls.addWidget(reset,1)
        layout.addLayout(controls)
        self.view=PBRGLView(self)
        layout.addWidget(self.view,1)
        form=QFormLayout()
        self.tiling=self._slider(1,100,10,10,form,"UV tiling")
        self.normal=self._slider(0,300,100,100,form,"Normal strength")
        self.rough=self._slider(5,100,55,100,form,"Default roughness")
        self.metal=self._slider(0,100,0,100,form,"Default metallic")
        self.light=self._slider(0,800,300,100,form,"Light intensity")
        layout.addLayout(form)
        self.tiling.valueChanged.connect(lambda v:self._set("tiling",v/10))
        self.normal.valueChanged.connect(lambda v:self._set("normal_strength",v/100))
        self.rough.valueChanged.connect(lambda v:self._set("roughness",v/100))
        self.metal.valueChanged.connect(lambda v:self._set("metallic",v/100))
        self.light.valueChanged.connect(lambda v:self._set("light_intensity",v/100))
        self.error_label=QLabel("Drag to orbit · scroll to zoom · maps update when generated")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

    @staticmethod
    def _slider(low,high,value,divisor,form,label):
        row=QWidget(); lay=QHBoxLayout(row); lay.setContentsMargins(0,0,0,0)
        slider=QSlider(Qt.Orientation.Horizontal); slider.setRange(low,high); slider.setValue(value)
        text=QLabel(f"{value/divisor:g}"); text.setMinimumWidth(42)
        slider.valueChanged.connect(lambda v,t=text,d=divisor:t.setText(f"{v/d:g}"))
        lay.addWidget(slider,1);lay.addWidget(text);form.addRow(label,row)
        return slider

    def _set(self,name,value):
        setattr(self.view,name,float(value));self.view.update()
    def _mode_changed(self,index):
        self.view.display_mode=index;self.view.update()
    def set_material(self,maps,albedo=None,normal_convention="opengl"):
        self.view.normal_y_sign = -1.0 if str(normal_convention).lower() in ("directx","dx","y-") else 1.0
        self.view.set_material(maps,albedo)
    def closeEvent(self,event):
        self.view.cleanup()
        super().closeEvent(event)
