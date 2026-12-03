"""The eval registry (v1 webui/evals.py): runs under <evals_dir>/<name>/eval.json plus artifacts (mp4, csv).

Auto runs are written by the policy runner (one folder per rollout); manual ones by the manager. Runs are
grouped by the resolved checkpoint; the operator rates and annotates from the UI.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

META_KEYS = ("model", "checkpoint", "task", "episodes", "successes", "success_rate", "rating", "notes", "operator",
             "checkpoint_inferred", "landmark", "judged")      # judged: a person set pass / fail, over the run's own ending
RUN_KEYS = ("steps", "duration_s", "exposure", "fps", "n_action_steps", "remote", "ended", "backend", "dataset",
            "video_error")


def evals_dir() -> Path:
    env = os.environ.get("RD_EVALS_DIR")
    if env:
        return Path(env)
    from rd_bringup import config
    return config.data_dir() / "outputs" / "evals"


def _guard(name: str) -> None:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"bad eval name: {name!r}")


def _read(run: Path) -> dict:
    p = run / "eval.json"
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except ValueError:
            return {}
    return {}


def _write(run: Path, data: dict) -> None:
    run.mkdir(parents=True, exist_ok=True)
    tmp = run / "eval.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    os.replace(tmp, run / "eval.json")


def _artifacts(run: Path) -> dict:
    return {"videos": sorted(os.path.basename(x) for x in glob.glob(str(run / "*.mp4"))),
            "csvs": sorted(os.path.basename(x) for x in glob.glob(str(run / "*.csv")))}


class EvalRegistry:
    def __init__(self, directory: Path | str | None = None):
        self.dir = Path(directory) if directory else evals_dir()

    def path(self, name: str) -> Path:
        _guard(name)
        return self.dir / name

    def list(self) -> list[dict[str, Any]]:
        out = []
        if not self.dir.is_dir():
            return out
        for run in sorted(p for p in self.dir.iterdir() if p.is_dir()):
            d = _read(run)
            item = {"name": run.name, "created": d.get("created") or run.stat().st_mtime, **_artifacts(run)}
            for k in META_KEYS + RUN_KEYS:
                if k in d:
                    item[k] = d[k]
            item["model_key"] = self.model_key(item)
            out.append(item)
        out.sort(key=lambda x: x["created"], reverse=True)
        return out

    def create(self, name: str, fields: dict) -> dict:
        run = self.path(name)
        early = _read(run) if (run / "eval.json").exists() else {}
        if "created" in early or any(k in early for k in RUN_KEYS):
            raise FileExistsError(name)          # a folder with artifacts but no eval.json yet is fine (the runner's)
        data = {"created": time.time(), "episodes": 0, "successes": 0}
        data.update({k: v for k, v in fields.items() if k in META_KEYS + RUN_KEYS})
        # A run still going can already have been judged (the deck's pass / fail key, a note from the page): that wrote
        # an eval.json with only the person's fields in it, and the run's own record is laid under it, not refused
        # (2026-12-02: a "fail" pressed during a pickup turned the run's ending into "error: FileExistsError").
        data.update({k: v for k, v in early.items() if k in META_KEYS})
        if data.get("episodes"):
            data["success_rate"] = round(float(data.get("successes", 0)) / float(data["episodes"]), 3)
        _write(run, data)
        return {"name": name, **data}

    def annotate(self, name: str, fields: dict) -> dict:
        run = self.path(name)
        if not run.is_dir():
            raise FileNotFoundError(name)
        d = _read(run)
        for k, v in fields.items():
            if k in META_KEYS:
                d[k] = v
        if d.get("episodes"):
            d["success_rate"] = round(float(d.get("successes", 0)) / float(d["episodes"]), 3)
        _write(run, d)
        return {"name": name, **d}

    def rename(self, name: str, new_name: str) -> dict:
        src, dst = self.path(name), self.path(new_name)
        if not src.is_dir():
            raise FileNotFoundError(name)
        if dst.exists():
            raise FileExistsError(new_name)
        os.rename(src, dst)
        return {"name": new_name, **_read(dst)}

    def delete(self, name: str) -> None:
        run = self.path(name)
        if run.is_dir():
            shutil.rmtree(run)

    @staticmethod
    def model_key(meta: dict) -> str:
        """The model a run belongs under: <training run>@<step> where the checkpoint path names them (however the path
        starts: the robot's, the GPU box's, or relative), else the model's name, else "unassigned"."""
        for v in (meta.get("checkpoint"), meta.get("model")):
            m = re.search(r"([^/]+)/checkpoints/([^/]+)", str(v or ""))
            if m:
                return f"{m.group(1)}@{m.group(2)}"
        m = re.fullmatch(r"([^/@]+)@([^/]+)", str(meta.get("model") or ""))
        if m:
            return f"{m.group(1)}@{m.group(2)}"
        name = str(meta.get("model") or "").rstrip("/").split("/")[-1]
        return name or "unassigned"

    def groups(self) -> list[dict[str, Any]]:
        """Per model: how many runs, how many rated, mean rating, success rate, how many were assigned by hand."""
        groups: dict[str, dict] = {}
        for e in self.list():
            key = e["model_key"]
            g = groups.setdefault(key, {"model": key, "model_key": key, "runs": 0, "ratings": [], "episodes": 0, "successes": 0,
                                        "latest": 0, "inferred": 0})
            g["runs"] += 1
            g["inferred"] += 1 if e.get("checkpoint_inferred") else 0
            if e.get("rating"):
                g["ratings"].append(float(e["rating"]))
            g["episodes"] += int(e.get("episodes") or 0)
            g["successes"] += int(e.get("successes") or 0)
            g["latest"] = max(g["latest"], float(e.get("created") or 0))
        out = []
        for g in groups.values():
            r = g.pop("ratings")
            g["rated"] = len(r)
            g["rating"] = round(sum(r) / len(r), 2) if r else None
            g["success_rate"] = round(g["successes"] / g["episodes"], 3) if g["episodes"] else None
            out.append(g)
        out.sort(key=lambda g: g["latest"], reverse=True)
        return out


class RolloutVideo:
    """What the cameras saw during a run, side by side, as rollout.mp4 beside the run's eval.json: the Evals tab plays
    it. H.264, which a browser plays. A video that cannot be written is given up on: it must never cost the run. Why
    it was given up on is kept in `error`, for the run's record.

    The encoder is PyAV's own libx264 where there is a PyAV, and OpenCV's writer otherwise. It was OpenCV's alone
    until 2026-12-03, and the OpenCV of the policy runner's Python on the robot (the pip wheel) has no H.264 encoder at
    all: every run on the robot gave up on its video, with a line in the log and nothing on the page. The system
    OpenCV of the workstation has one, which is why it worked there."""

    def __init__(self, path, fps: float, height: int = 360, log=lambda s: None):
        self.path, self.fps, self.height, self.log = str(path), float(fps), int(height), log
        self._write = self._finish = None
        self._size = None
        self._dead = False
        self.frames = 0
        self.error = ""
        self.encoder = ""

    def _open(self, size) -> None:
        """An H.264 writer for RGB frames of this size (both even)."""
        try:
            import av
        except ImportError:
            av = None
        if av is not None:
            from fractions import Fraction
            box = av.open(self.path, mode="w", options={"movflags": "faststart"})
            st = box.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1000))
            st.width, st.height, st.pix_fmt = size[0], size[1], "yuv420p"
            st.options = {"preset": "veryfast", "crf": "26", "threads": "2"}      # light: it runs beside the policy

            def write(rgb):
                f = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                f.pts = self.frames
                for packet in st.encode(f):
                    box.mux(packet)

            def finish():
                try:
                    for packet in st.encode():
                        box.mux(packet)
                finally:
                    box.close()
            self._write, self._finish, self.encoder = write, finish, "PyAV libx264"
            return
        import cv2
        w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"avc1"), self.fps, size)
        if not w.isOpened():
            raise RuntimeError("no H.264 encoder in this Python: no PyAV (pip install av), and its OpenCV has none")
        self._write, self._finish, self.encoder = (lambda rgb: w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))), w.release, "OpenCV avc1"

    def add(self, images: dict) -> None:
        if self._dead:
            return
        try:
            import cv2
            import numpy as np
            tiles = []
            for name in sorted(images):
                im = images[name]
                h, w = im.shape[:2]
                tiles.append(cv2.resize(im, (max(2, int(round(w * self.height / h)) // 2 * 2), self.height), interpolation=cv2.INTER_AREA))
            frame = np.ascontiguousarray(np.hstack(tiles))
            if self._write is None:
                self._size = (frame.shape[1], frame.shape[0])
                self._open(self._size)
            if (frame.shape[1], frame.shape[0]) != self._size:
                frame = cv2.resize(frame, self._size)
            self._write(frame)
            self.frames += 1
        except Exception as e:  # noqa: BLE001
            self._dead = True
            self.error = f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
            self.log(f"rollout video given up on: {self.error}")

    def close(self) -> None:
        if self._finish is not None:
            try:
                self._finish()
            except Exception as e:  # noqa: BLE001
                self._dead = True
                self.error = self.error or f"{type(e).__name__}: {e}"
                self.log(f"rollout video not finished: {self.error}")
            self._write = self._finish = None
        if (self._dead or not self.frames) and os.path.exists(self.path):
            try:
                os.remove(self.path)             # half a file would show as a video that does not play
            except OSError:
                pass
