import glob
import json
import os
import subprocess
import sys
import time

MCP_EXE = r"C:\Users\brice\AppData\Roaming\npm\node_modules\@el4cteo\rust-blender-mcp\node_modules\@el4cteo\rust-blender-mcp-win32-x64\bin\rust-blender-mcp.exe"
BASE_DIR = r"D:\IA\BlenderMCPRust\immunite_interactive"
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
SCRIPTS_DIR = os.path.join(BASE_DIR, "blender_scripts")
RENDERS_DIR = os.path.join(BASE_DIR, "renders")

SCENE_CONFIGS = {
    "1": {
        "blend": r"D:\IA\BlenderMCPRust\bloodstream_phagocytosis\bloodstream_phagocytosis.blend",
        "script": None,
        "hero_frame": 48,
        "hero_png": os.path.join(ASSETS_DIR, "scene1_hero.png"),
        "video_mp4": os.path.join(ASSETS_DIR, "scene1_video.mp4"),
        "frames_dir": os.path.join(RENDERS_DIR, "scene1_frames"),
        "idmap_png": os.path.join(RENDERS_DIR, "scene1_idmap.png"),
    },
    "2": {
        "blend": os.path.join(RENDERS_DIR, "scene2_humoral.blend"),
        "script": os.path.join(SCRIPTS_DIR, "build_scene2_humoral.py"),
        "hero_frame": 64,
        "hero_png": os.path.join(ASSETS_DIR, "scene2_hero.png"),
        "video_mp4": os.path.join(ASSETS_DIR, "scene2_video.mp4"),
        "frames_dir": os.path.join(RENDERS_DIR, "scene2_frames"),
        "idmap_png": os.path.join(RENDERS_DIR, "scene2_idmap.png"),
    },
    "3": {
        "blend": os.path.join(RENDERS_DIR, "scene3_cellular.blend"),
        "script": os.path.join(SCRIPTS_DIR, "build_scene3_cellular.py"),
        "hero_frame": 62,
        "video_end": 160,
        "hero_png": os.path.join(ASSETS_DIR, "scene3_hero.png"),
        "video_mp4": os.path.join(ASSETS_DIR, "scene3_video.mp4"),
        "frames_dir": os.path.join(RENDERS_DIR, "scene3_frames"),
        "idmap_png": os.path.join(RENDERS_DIR, "scene3_idmap.png"),
    },
}


class RustBlenderMCPClient:
    def __init__(self):
        os.makedirs(ASSETS_DIR, exist_ok=True)
        os.makedirs(RENDERS_DIR, exist_ok=True)
        self.proc = subprocess.Popen(
            [MCP_EXE, "--exec", "full", "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=BASE_DIR,
        )
        self._msg_id = 0
        self.call_rpc("initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "antigravity-immunite", "version": "1.0"},
        })
        self.notify("notifications/initialized", {})

    def notify(self, method, params):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()

    def call_rpc(self, method, params):
        self._msg_id += 1
        req_id = self._msg_id
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read()
                raise RuntimeError(f"MCP closed unexpectedly:\n{err}")
            data = json.loads(line)
            if data.get("id") == req_id:
                if "error" in data:
                    raise RuntimeError(f"RPC error on {method}: {data['error']}")
                return data["result"]

    def tool(self, name, arguments):
        t0 = time.time()
        res = self.call_rpc("tools/call", {"name": name, "arguments": arguments})
        dt = time.time() - t0
        is_err = res.get("isError", False)
        summary = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if is_err:
            raise RuntimeError(f"Tool '{name}' failed ({dt:.2f}s):\n{summary}")
        print(f"[MCP {name}] ({dt:.2f}s) -> {summary[:420]}", flush=True)
        return summary, dt

    def close(self):
        try:
            self.tool("session", {"action": "close"})
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def encode_pngs_to_mp4(mcp, png_paths, out_mp4, width=848, height=480, fps=12):
    png_list_json = json.dumps(png_paths)
    code = f"""
import bpy, os, json
pngs = json.loads({png_list_json!r})
out_mp4 = {out_mp4!r}
vse_scene = bpy.data.scenes.new("VSE_Encode")
vse_scene.frame_start = 1
vse_scene.frame_end = len(pngs)
vse_scene.render.fps = {fps}
vse_scene.render.resolution_x = {width}
vse_scene.render.resolution_y = {height}
vse_scene.render.resolution_percentage = 100
vse_scene.view_settings.view_transform = "Standard"
vse_scene.view_settings.look = "None"
vse_scene.view_settings.exposure = 0.0
vse_scene.view_settings.gamma = 1.0
vse_scene.sequence_editor_create()
seq_all = getattr(vse_scene.sequence_editor, "strips", None) or vse_scene.sequence_editor.sequences
strip = seq_all.new_image(name="Seq", filepath=pngs[0], channel=1, frame_start=1)
for p in pngs[1:]:
    strip.elements.append(os.path.basename(p))
vse_scene.render.image_settings.file_format = "FFMPEG"
vse_scene.render.ffmpeg.format = "MPEG4"
vse_scene.render.ffmpeg.codec = "H264"
vse_scene.render.ffmpeg.constant_rate_factor = "HIGH"
vse_scene.render.ffmpeg.ffmpeg_preset = "GOOD"
vse_scene.render.filepath = out_mp4
bpy.ops.render.render(animation=True, scene=vse_scene.name)
print(f"MP4_OK: {{out_mp4}} ({{os.path.getsize(out_mp4)}} bytes, {{len(pngs)}} frames)")
"""
    mcp.tool("exec", {"code": code, "label": "Encode MP4 via VSE", "timeout_s": 180})


def cmd_hero(scene_id):
    cfg = SCENE_CONFIGS[scene_id]
    mcp = RustBlenderMCPClient()
    try:
        mcp.tool("session", {"action": "launch", "headless": True, "factory_startup": True})
        with open(cfg["script"], "r", encoding="utf-8") as f:
            code = f.read()
        mcp.tool("exec", {"code": code, "label": f"Build Scene {scene_id}", "timeout_s": 120})
        mcp.tool("file", {"action": "save_as", "path": cfg["blend"], "no_thumbnail": True, "verify": True})
        _, dt = mcp.tool("render", {
            "action": "run",
            "engine": "CYCLES",
            "samples": 24,
            "resolution": [1280, 720],
            "frame": cfg["hero_frame"],
            "output": cfg["hero_png"],
            "preview_size": 0,
        })
        print(f"SCENE_{scene_id}_HERO_DONE: {cfg['hero_png']} in {dt:.2f}s", flush=True)
    finally:
        mcp.close()


def cmd_video(scene_id):
    cfg = SCENE_CONFIGS[scene_id]
    os.makedirs(cfg["frames_dir"], exist_ok=True)
    mcp = RustBlenderMCPClient()
    try:
        mcp.tool("session", {"action": "launch", "headless": True, "file": cfg["blend"]})
        opt_code = """
import bpy
s = bpy.context.scene
s.render.use_motion_blur = False
s.render.use_persistent_data = True
s.cycles.max_bounces = 2
s.cycles.diffuse_bounces = 1
s.cycles.glossy_bounces = 1
s.cycles.transmission_bounces = 2
s.cycles.transparent_max_bounces = 8
s.cycles.adaptive_threshold = 0.055
if hasattr(s.cycles, "denoising_prefilter"):
    try:
        s.cycles.denoising_prefilter = "FAST"
    except Exception:
        pass
mat_endo = bpy.data.materials.get("Mat_Endothelium")
if mat_endo and mat_endo.use_nodes:
    for n in mat_endo.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED" and "Subsurface Weight" in n.inputs:
            n.inputs["Subsurface Weight"].default_value = 0.0
for obj in bpy.data.objects:
    for m in obj.modifiers:
        if m.type == "SUBSURF":
            if obj.name == "Vessel_Endothelium":
                m.render_levels = 1
            else:
                m.render_levels = 0
print("VIDEO_CYCLES_OPTIMIZED")
"""
        mcp.tool("exec", {"code": opt_code, "label": "Optimize Cycles for Video"})
        end_f = cfg.get("video_end", 96)
        prefix = os.path.join(cfg["frames_dir"], "frame_")
        t0 = time.time()
        mcp.tool("render", {
            "action": "run",
            "engine": "CYCLES",
            "samples": 8,
            "resolution": [848, 480],
            "frames": [1, end_f - 3, 3],
            "output": prefix,
            "skip_existing": True,
            "preview_size": 0,
        })
        f_end = os.path.join(cfg["frames_dir"], f"frame_{end_f:04d}.png")
        if not os.path.exists(f_end):
            mcp.tool("render", {
                "action": "run",
                "engine": "CYCLES",
                "samples": 8,
                "resolution": [848, 480],
                "frame": end_f,
                "output": f_end,
                "preview_size": 0,
            })
        pngs = sorted(glob.glob(os.path.join(cfg["frames_dir"], "frame_*.png")))
        print(f"SCENE_{scene_id}_FRAMES_DONE: {len(pngs)} frames in {time.time() - t0:.1f}s", flush=True)
        encode_pngs_to_mp4(mcp, pngs, cfg["video_mp4"], width=848, height=480, fps=12)
    finally:
        mcp.close()


if __name__ == "__main__":
    action = sys.argv[1]
    sid = sys.argv[2] if len(sys.argv) > 2 else "2"
    if action == "hero":
        cmd_hero(sid)
    elif action == "video":
        cmd_video(sid)
    else:
        raise SystemExit(f"Unknown action: {action}")
