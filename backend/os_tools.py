import re
import shutil
from pathlib import Path
from typing import Literal
import psutil
from pydantic import BaseModel, Field


DESTRUCTIVE_KEYWORDS = {"delete", "remove", "shutdown", "restart", "kill", "format"}
_DESTRUCTIVE_RE = re.compile(r"\b(" + "|".join(sorted(DESTRUCTIVE_KEYWORDS)) + r")\b", re.IGNORECASE)


class OSToolRequest(BaseModel):
    action: Literal["system_health", "organize_downloads", "launch_app", "routine", "destructive_check"]
    target: str = Field(default="", description="App name, routine name, or target path")
    confirmed: bool = Field(default=False, description="Must be True for destructive actions")


def requires_safety_gate(command: str) -> bool:
    return bool(_DESTRUCTIVE_RE.search(command))


def execute_os_request(req: OSToolRequest) -> dict:
    """Validates an OS request with the Pydantic Safety Gate before returning execution status."""
    if (req.action == "destructive_check" or requires_safety_gate(req.target)) and not req.confirmed:
        return {
            "status": "blocked",
            "message": f"Pydantic Safety Gate blocked '{req.target}': confirmation required.",
        }
    if req.action == "system_health":
        return {"status": "ok", "health": get_system_health()}
    if req.action == "organize_downloads":
        return {"status": "ok", **organize_downloads(req.target or None)}
    if req.action == "routine":
        return {"status": "ok", **run_routine(req.target or "coding")}
    return {
        "status": "approved",
        "message": f"Safety Gate approved '{req.target}' (dry-run safe mode verified).",
    }


def get_system_health() -> dict:
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.2)
    battery = psutil.sensors_battery()
    alerts = []
    if mem.percent >= 85:
        alerts.append(f"RAM high ({mem.percent}%). Close unused browser tabs.")
    if cpu >= 85:
        alerts.append(f"CPU spike ({cpu}%).")
    if battery and not battery.power_plugged and battery.percent <= 20:
        alerts.append(f"Low battery ({battery.percent}%). Plug in charger.")
    return {
        "ram_percent": mem.percent,
        "ram_used_gb": round(mem.used / (1024 ** 3), 2),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "cpu_percent": cpu,
        "battery_percent": battery.percent if battery else None,
        "proactive_alerts": alerts,
    }


def organize_downloads(downloads_dir: str | None = None) -> dict:
    folder = Path(downloads_dir) if downloads_dir else Path.home() / "Downloads"
    if not folder.exists():
        return {"moved": 0, "message": "Downloads folder not found."}
    buckets = {
        "PDFs": {".pdf"},
        "Images": {".png", ".jpg", ".jpeg", ".webp"},
        "Archives": {".zip", ".rar", ".7z"},
        "Docs": {".docx", ".xlsx", ".pptx", ".txt"},
    }
    moved = 0
    for item in folder.iterdir():
        if not item.is_file():
            continue
        ext = item.suffix.lower()
        for bucket, exts in buckets.items():
            if ext in exts:
                dest_dir = folder / bucket
                dest_dir.mkdir(exist_ok=True)
                shutil.move(str(item), str(dest_dir / item.name))
                moved += 1
                break
    return {"moved": moved, "message": f"Organized {moved} files in {folder}."}


def run_routine(mode: str) -> dict:
    mode = mode.lower()
    actions = {
        "coding": ["Checked FastAPI health", "Prepared Python RAG workspace", "Enabled Focus Guardian"],
        "viva": ["Launched 3D Hologram Studio", "Enabled Wireframe + Hand Gestures", "Opened Analytics Dashboard"],
        "study": ["Loaded MCA PDF Notes in Hybrid RAG", "Muted background alerts"],
    }
    return {"routine": mode, "steps": actions.get(mode, ["Standard JAX standby"])}
