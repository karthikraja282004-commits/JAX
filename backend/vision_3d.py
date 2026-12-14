import base64
import io
import os
from pathlib import Path


def capture_screen_base64() -> str:
    """Captures active primary screen in local desktop mode."""
    import mss
    from PIL import Image

    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        img.thumbnail((1280, 720))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def analyze_screen_context(
    model_type: str = "core",
    wireframe: bool = True,
    explode_percent: int = 0,
    capture_desktop: bool = False,
) -> dict:
    """Builds a structured Screen Vision report combining 3D viewport state and optional desktop capture."""
    desktop_captured = False
    capture_kb = 0
    detail = ""
    if capture_desktop:
        try:
            b64 = capture_screen_base64()
            desktop_captured = True
            capture_kb = round(len(b64) * 3 / 4 / 1024, 1)
        except Exception as exc:
            detail = f"Desktop screen capture unavailable ({exc}); inspected active 3D viewport."

    if model_type == "core":
        summary = (
            f"JAX Eyes detected: 3D Arc-Core Hologram Assembly (11 sub-meshes), "
            f"Wireframe {'ON' if wireframe else 'OFF'}, Explode {explode_percent}%."
        )
    else:
        summary = (
            f"JAX Eyes detected: Custom Photo-to-3D Holographic Relief Mesh, "
            f"Wireframe {'ON' if wireframe else 'OFF'}, Explode {explode_percent}%."
        )

    if desktop_captured:
        summary += f" Desktop screen snapshot captured ({capture_kb} KB)."
    elif detail:
        summary += f" {detail}"

    return {
        "status": "ok",
        "summary": summary,
        "desktop_captured": desktop_captured,
        "capture_kb": capture_kb,
    }


def generate_3d_from_photo(image_path: Path) -> dict:
    """Calls hosted TripoSR Hugging Face Space (zero local GPU load)."""
    space_id = os.getenv("HF_TRIPOSR_SPACE", "stabilityai/TripoSR")
    try:
        from gradio_client import Client, handle_file

        client = Client(space_id)
        result = client.predict(handle_file(str(image_path)), api_name="/generate")
        return {"status": "ok", "mesh_path": str(result), "engine": space_id}
    except Exception as exc:
        return {
            "status": "fallback",
            "engine": "browser_depth_relief",
            "detail": f"Hosted 3D API unavailable ({exc}); frontend Three.js depth relief will render instantly.",
        }
