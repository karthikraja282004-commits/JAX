import os
import time
from typing import TypedDict
import httpx
from langgraph.graph import StateGraph, END
from backend.os_tools import requires_safety_gate, get_system_health, run_routine, organize_downloads
from backend.rag_engine import HybridRAGEngine

_PLACEHOLDER_KEYS = {"", "your_free_groq_api_key_here", "changeme"}
_GROQ_PREFERRED_MODELS = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b")
_CACHED_GROQ_MODEL: str | None = None


def has_groq_key() -> bool:
    return os.getenv("GROQ_API_KEY", "").strip() not in _PLACEHOLDER_KEYS


def _resolve_groq_model(api_key: str) -> str:
    global _CACHED_GROQ_MODEL
    env_model = os.getenv("GROQ_MODEL", "").strip()
    if env_model:
        return env_model
    if _CACHED_GROQ_MODEL:
        return _CACHED_GROQ_MODEL
    try:
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=3.0,
        )
        if resp.status_code == 200:
            ids = {m.get("id", "") for m in resp.json().get("data", []) if m.get("id")}
            for candidate in _GROQ_PREFERRED_MODELS:
                if candidate in ids:
                    _CACHED_GROQ_MODEL = candidate
                    return candidate
            for mid in sorted(ids):
                if not any(skip in mid for skip in ("whisper", "orpheus", "guard", "safeguard")):
                    _CACHED_GROQ_MODEL = mid
                    return mid
    except Exception:
        pass
    return _GROQ_PREFERRED_MODELS[0]


def _resolve_ollama_model(base_url: str, preferred: str) -> str | None:
    """Checks installed Ollama models fast so missing models or stopped daemons fail without delay."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.0)
        if resp.status_code != 200:
            return None
        names = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        if not names:
            return None
        for name in names:
            if name == preferred or name.split(":")[0] == preferred.split(":")[0]:
                return name
        for name in names:
            if "embed" not in name.lower():
                return name
    except Exception:
        return None
    return None


def _lang_hint(lang: str) -> str:
    if lang == "ta-IN":
        return "Reply naturally in Tamil (தமிழ்)."
    if lang == "en-US":
        return "Reply concisely in English."
    return "Reply naturally in Tanglish (Tamil + English mix) or Indian English matching the user's style."


class JAXState(TypedDict):
    query: str
    lang: str
    offline: bool
    route: str
    response: str
    citations: list[dict]
    requires_confirm: bool
    model_used: str
    latency_ms: int
    ui_action: str


class JAXOrchestrator:
    def __init__(self, rag: HybridRAGEngine) -> None:
        self.rag = rag
        self.graph = self._build_graph()

    def _get_llm_candidates(self, offline: bool):
        candidates = []
        if not offline and has_groq_key():
            try:
                from langchain_groq import ChatGroq
                api_key = os.getenv("GROQ_API_KEY", "").strip()
                groq_model = _resolve_groq_model(api_key)
                candidates.append(
                    (
                        ChatGroq(model=groq_model, temperature=0.2, max_retries=0, timeout=15),
                        f"groq-{groq_model}",
                    )
                )
            except Exception:
                pass
        try:
            from langchain_ollama import ChatOllama
            preferred = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            resolved = _resolve_ollama_model(base_url, preferred)
            if resolved:
                candidates.append(
                    (
                        ChatOllama(
                            model=resolved,
                            base_url=base_url,
                            temperature=0.2,
                            num_predict=160,
                            client_kwargs={"timeout": 15.0},
                        ),
                        f"ollama-{resolved}",
                    )
                )
        except Exception:
            pass
        return candidates

    def _invoke_llm(self, prompt: str, offline: bool) -> tuple[str | None, str]:
        for llm, model_name in self._get_llm_candidates(offline):
            try:
                return str(llm.invoke(prompt).content), model_name
            except Exception:
                continue
        return None, "rule-fallback"

    def _classify_node(self, state: JAXState) -> JAXState:
        q = state["query"].lower().strip()
        if requires_safety_gate(q):
            state["route"] = "safety_gate"
            state["requires_confirm"] = True
        elif any(k in q for k in ("explode", "wireframe", "zoom in", "zoom out")) or (
            "reset" in q and any(w in q for w in ("3d", "hologram", "model", "view")) or q == "reset"
        ):
            state["route"] = "3d_studio"
        elif any(k in q for k in ("coding mode", "viva mode", "study mode")):
            state["route"] = "routine"
        elif any(k in q for k in ("ram", "cpu", "battery", "system", "downloads")):
            state["route"] = "os_agent"
        elif any(k in q for k in ("pdf", "notes", "rag", "document", "explain", "architecture", "safety rule", "mca")):
            state["route"] = "rag_agent"
        else:
            state["route"] = "llm_chat"
        return state

    def _execute_node(self, state: JAXState) -> JAXState:
        t0 = time.perf_counter()
        route = state["route"]
        q = state["query"].lower()
        lang_instruction = _lang_hint(state["lang"])

        if route == "safety_gate":
            state["response"] = (
                f"Pydantic Safety Gate paused '{state['query']}'. Confirm in Dynamic Island to continue."
            )
            state["model_used"] = "pydantic-guard"
        elif route == "3d_studio":
            state["model_used"] = "threejs-controller"
            if "explode" in q:
                state["ui_action"] = "explode"
                state["response"] = "3D Hologram parts explode toggle panniten!"
            elif "wireframe" in q:
                state["ui_action"] = "wireframe"
                state["response"] = "Hologram wireframe mode toggle panniten."
            elif "zoom in" in q:
                state["ui_action"] = "zoom_in"
                state["response"] = "Zoomed in on 3D hologram."
            elif "zoom out" in q:
                state["ui_action"] = "zoom_out"
                state["response"] = "Zoomed out on 3D hologram."
            else:
                state["ui_action"] = "reset"
                state["response"] = "3D Hologram position reset aayiduchu."
        elif route == "os_agent":
            if "downloads" in q and any(k in q for k in ("organize", "sort", "clean")):
                res = organize_downloads()
                state["response"] = res["message"]
                state["model_used"] = "os-automation"
            else:
                health = get_system_health()
                state["response"] = (
                    f"System healthy-aa irukku! RAM: {health['ram_percent']}% "
                    f"({health['ram_used_gb']}/{health['ram_total_gb']} GB), CPU: {health['cpu_percent']}%."
                )
                state["model_used"] = "psutil-local"
        elif route == "routine":
            mode = "coding" if "coding" in q else ("viva" if "viva" in q else "study")
            res = run_routine(mode)
            state["ui_action"] = f"routine:{mode}"
            state["response"] = f"{mode.title()} Mode activated: " + ", ".join(res["steps"])
            state["model_used"] = "routine-engine"
        elif route == "rag_agent":
            hits = self.rag.search(state["query"], top_k=2)
            state["citations"] = hits
            context = "\n".join(f"[{h['source']} {h['page']}] {h['text']}" for h in hits)
            if context:
                prompt = (
                    f"You are JAX, a helpful multimodal AI assistant. {lang_instruction} "
                    f"Answer strictly from this context and cite source+page:\n{context}\n\nQuestion: {state['query']}"
                )
                reply, model_name = self._invoke_llm(prompt, state["offline"])
                if reply:
                    state["response"] = reply
                    state["model_used"] = model_name
                else:
                    state["response"] = hits[0]["text"]
                    state["model_used"] = "hybrid-rag-local"
            else:
                state["response"] = "No matching RAG documents uploaded yet. Upload a PDF/TXT note first."
                state["model_used"] = "hybrid-rag-local"
        else:
            prompt = (
                f"You are JAX (Apple Siri-style 3D multimodal AI assistant). {lang_instruction} "
                f"Keep your reply concise and helpful: {state['query']}"
            )
            reply, model_name = self._invoke_llm(prompt, state["offline"])
            state["model_used"] = model_name
            if reply:
                state["response"] = reply
            else:
                hits = self.rag.search(state["query"], top_k=1)
                if hits:
                    state["citations"] = hits
                    state["response"] = (
                        f"{hits[0]['text']} "
                        f"(Add GROQ_API_KEY in .env or start Ollama {os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')} for full LLM chat.)"
                    )
                else:
                    state["response"] = (
                        "JAX ready! Add GROQ_API_KEY in .env or run Ollama "
                        f"({os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')}) for full LLM replies, "
                        "or try 3D commands, Routines, RAM check, and Hybrid RAG queries."
                    )

        state["latency_ms"] = max(1, int((time.perf_counter() - t0) * 1000))
        return state

    def _build_graph(self):
        sg = StateGraph(JAXState)
        sg.add_node("classify", self._classify_node)
        sg.add_node("execute", self._execute_node)
        sg.set_entry_point("classify")
        sg.add_edge("classify", "execute")
        sg.add_edge("execute", END)
        return sg.compile()

    def run(self, query: str, lang: str = "en-IN", offline: bool = False) -> JAXState:
        init_state: JAXState = {
            "query": query,
            "lang": lang,
            "offline": offline,
            "route": "",
            "response": "",
            "citations": [],
            "requires_confirm": False,
            "model_used": "",
            "latency_ms": 0,
            "ui_action": "",
        }
        return self.graph.invoke(init_state)
