import json
import asyncio
from pathlib import Path
from google import genai
from google.genai import types
from pydantic import BaseModel

import numpy as np

from app.config import get_settings
from app.services.run_service import ExplainabilityUnavailableError, RunService, bbox_to_slices, grid_stats
from app.services import chat_tools
from app.constants import VAR_CODES

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "aether_system.md"
EXPLAINABILITY_MIN_PROB = 0.15
HIGH_RISK_CELL_THRESHOLD = 0.50

class ChatAgent:
    def __init__(self, svc: RunService, client: genai.Client):
        self.svc = svc
        self.client = client
        self.settings = get_settings()
        
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            self.system_prompt_template = f.read()

    def _provenance_dict(self, run_id: str) -> dict:
        doc = self.svc.run_document(run_id) if hasattr(self.svc, "run_document") else {}
        st = self.svc.runner.status_dict() if hasattr(self.svc.runner, "status_dict") else {}
        return {
            "run_id": run_id,
            "data_source": doc.get("source_model", "SYNTHETIC"),
            "data_manifest_verified": bool(doc.get("data_manifest_verified", False)),
            "init_time": doc.get("init_time").isoformat() if hasattr(doc.get("init_time"), "isoformat") else str(doc.get("init_time", "unavailable")),
            "model_loaded": bool(st.get("model_loaded", False)),
            "model_lifecycle": st.get("lifecycle", "UNKNOWN"),
            "checkpoint_verified": bool(st.get("checkpoint_verified", False)),
            "model_sha256": st.get("weights_sha256"),
            "calibration_loaded": bool(st.get("calibration_loaded", False)),
            "prediction_source": st.get("prediction_source", "MODEL_UNAVAILABLE"),
        }

    def _get_provenance(self, run_id: str) -> str:
        p = self._provenance_dict(run_id)
        cal = "with Platt calibration" if p["calibration_loaded"] else "without Platt calibration"
        data_label = (
            f"Verified NOAA GFS cycle ({p['init_time']})"
            if p["data_manifest_verified"] and p["data_source"] == "GFS"
            else f"SYNTHETIC/unverified input ({p['run_id']})"
        )
        if p["model_loaded"] and p["checkpoint_verified"]:
            sha_short = (p["model_sha256"] or "")[:12]
            return (
                f"{data_label} evaluated by verified trained BustNet "
                f"(sha256={sha_short}, {cal}, lifecycle={p['model_lifecycle']})."
            )
        return (
            f"{data_label}; trained BustNet checkpoint is NOT loaded "
            f"(lifecycle={p['model_lifecycle']}, prediction_source={p['prediction_source']})."
        )

    def build_system_prompt(self, run_id: str) -> str:
        provenance = self._get_provenance(run_id)
        return self.system_prompt_template.replace("{{provenance}}", provenance)

    def _get_run_summary(self, run_id: str) -> dict:
        doc = self.svc.run_document(run_id)
        return {
            "grid": doc["grid"],
            "lead_times": doc["n_lead_times"],
            "variables": doc["variables"],
            "provenance": self._get_provenance(run_id),
            "runtime_provenance": self._provenance_dict(run_id),
        }

    def _get_hotspots(self, run_id: str, day: int, top_k: int, threshold: float) -> list:
        dets = self.svc.detections(run_id)
        filtered = [d for d in dets if d["lead_time"] == day and d["peak_probability"] >= threshold]
        filtered.sort(key=lambda x: x["peak_probability"], reverse=True)
        return [
            {
                "lat": d["centroid"]["coordinates"][1],
                "lon": d["centroid"]["coordinates"][0],
                "probability": d["peak_probability"],
                "variable": d["variable"]
            }
            for d in filtered[:top_k]
        ]

    def _get_region_stats(self, run_id: str, day: int, bbox: list[float]) -> dict:
        rows, cols = bbox_to_slices(bbox)
        res = self.svc.get_result(run_id)
        t_idx = max(0, min(int(day) - 1, res.bust.shape[0] - 1))

        prob_slice = np.asarray(res.bust[t_idx, :, rows, cols], dtype=np.float32)
        err_slice = np.abs(np.asarray(res.error[t_idx, :, rows, cols], dtype=np.float32))
        if prob_slice.size == 0:
            return {
                "day": int(day),
                "bbox": list(bbox),
                "mean_bust_probability": 0.0,
                "max_bust_probability": 0.0,
                "p95_bust_probability": 0.0,
                "predicted_error_mean": 0.0,
                "predicted_error_max": 0.0,
                "high_risk_cell_count": 0,
                "by_variable": {},
            }

        by_var = {}
        for vi, vc in enumerate(VAR_CODES):
            pv = prob_slice[vi]
            ev = err_slice[vi]
            by_var[vc] = {
                "mean_bust_probability": round(float(pv.mean()), 4),
                "max_bust_probability": round(float(pv.max()), 4),
                "p95_bust_probability": round(float(np.percentile(pv, 95)), 4),
                "predicted_error_mean": round(float(ev.mean()), 4),
                "predicted_error_max": round(float(ev.max()), 4),
                "high_risk_cell_count": int((pv >= HIGH_RISK_CELL_THRESHOLD).sum()),
            }

        p_max_cell = np.max(prob_slice, axis=0)
        return {
            "day": int(day),
            "bbox": list(bbox),
            "mean_bust_probability": round(float(prob_slice.mean()), 4),
            "max_bust_probability": round(float(prob_slice.max()), 4),
            "p95_bust_probability": round(float(np.percentile(prob_slice, 95)), 4),
            "predicted_error_mean": round(float(err_slice.mean()), 4),
            "predicted_error_max": round(float(err_slice.max()), 4),
            "high_risk_cell_count": int((p_max_cell >= HIGH_RISK_CELL_THRESHOLD).sum()),
            "by_variable": by_var,
        }

    def _get_attribution(self, run_id: str, lat: float, lon: float, day: int) -> dict:
        from app.services.run_service import lat_index, lon_index

        res = self.svc.get_result(run_id)
        i, j = lat_index(lat), lon_index(lon)
        t_idx = max(0, min(int(day) - 1, res.bust.shape[0] - 1))

        best_var = VAR_CODES[0]
        best_prob = -1.0
        for v_idx, var_code in enumerate(VAR_CODES):
            p = float(res.bust[t_idx, v_idx, i, j])
            if p > best_prob:
                best_prob = p
                best_var = var_code

        if best_prob < EXPLAINABILITY_MIN_PROB:
            return {
                "available": False,
                "target_variable": best_var,
                "bust_probability": round(best_prob, 4),
                "threshold": EXPLAINABILITY_MIN_PROB,
                "reason": "No sufficiently significant bust prediction at this location and lead day.",
            }

        try:
            attr = self.svc.attribution(run_id, best_var, day, lat, lon)
        except ExplainabilityUnavailableError as exc:
            return {
                "available": False,
                "target_variable": best_var,
                "bust_probability": round(best_prob, 4),
                "reason": str(exc),
            }

        return {
            "available": True,
            "target_variable": best_var,
            "bust_probability": round(best_prob, 4),
            "top_drivers": [
                {"variable": d["channel_name"], "score": d["score"], "sign": d["sign"]}
                for d in attr["drivers"][:3]
            ],
            "narrative": attr["narrative"],
        }

    def _compare_days(self, run_id: str, day_a: int, day_b: int, bbox: list[float] = None) -> dict:
        res = self.svc.get_result(run_id)
        ta = max(0, min(int(day_a) - 1, res.bust.shape[0] - 1))
        tb = max(0, min(int(day_b) - 1, res.bust.shape[0] - 1))
        if bbox is not None:
            rows, cols = bbox_to_slices(bbox)
            pa = np.asarray(res.bust[ta, :, rows, cols], dtype=np.float32)
            pb = np.asarray(res.bust[tb, :, rows, cols], dtype=np.float32)
        else:
            pa = np.asarray(res.bust[ta], dtype=np.float32)
            pb = np.asarray(res.bust[tb], dtype=np.float32)

        mean_a = float(pa.mean()) if pa.size else 0.0
        mean_b = float(pb.mean()) if pb.size else 0.0
        max_a = float(pa.max()) if pa.size else 0.0
        max_b = float(pb.max()) if pb.size else 0.0
        delta_mean = mean_b - mean_a
        delta_max = max_b - max_a

        if delta_mean > 0.005:
            trend = "increasing"
        elif delta_mean < -0.005:
            trend = "decreasing"
        else:
            trend = "unchanged"

        by_var = {}
        for vi, vc in enumerate(VAR_CODES):
            va_m = float(pa[vi].mean()) if pa[vi].size else 0.0
            vb_m = float(pb[vi].mean()) if pb[vi].size else 0.0
            by_var[vc] = {
                "day_a_mean": round(va_m, 4),
                "day_b_mean": round(vb_m, 4),
                "delta_mean": round(vb_m - va_m, 4),
                "delta_max": round(float(pb[vi].max() - pa[vi].max()), 4) if pa[vi].size else 0.0,
            }

        return {
            "run_id": run_id,
            "day_a": int(day_a),
            "day_b": int(day_b),
            "bbox": list(bbox) if bbox is not None else None,
            "day_a_mean": round(mean_a, 4),
            "day_b_mean": round(mean_b, 4),
            "day_a_max": round(max_a, 4),
            "day_b_max": round(max_b, 4),
            "delta_mean": round(delta_mean, 4),
            "delta_max": round(delta_max, 4),
            "trend": trend,
            "by_variable": by_var,
        }

    async def stream_chat(self, message: str, history: list, ui_snapshot: dict):
        run_id = ui_snapshot.get("run_id") or self.svc.default_run_id()
        sys_prompt = self.build_system_prompt(run_id)
        
        # Build context
        context_msg = f"User Message: {message}\n\nCurrent UI State:\n{json.dumps(ui_snapshot)}"
        
        # We define a list of callables for google-genai
        tool_funcs = [
            chat_tools.get_run_summary,
            chat_tools.get_hotspots,
            chat_tools.get_region_stats,
            chat_tools.get_attribution,
            chat_tools.compare_days,
            chat_tools.set_day,
            chat_tools.select_point,
            chat_tools.set_layer,
            chat_tools.highlight_bbox,
            chat_tools.fly_to
        ]

        # Build explicit conversation history so raw Part objects (incl. thought_signature) stay intact.
        contents: list[types.Content] = [
            types.Content(
                role="user" if h.role == "user" else "model",
                parts=[types.Part.from_text(text=h.content)],
            )
            for h in history
        ]
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=context_msg)]))

        model_name = self.settings.GEMINI_MODEL_FAST or self.settings.GEMINI_MODEL_PRO
        gen_cfg = types.GenerateContentConfig(
            system_instruction=sys_prompt,
            tools=tool_funcs,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True, maximum_remote_calls=None
            ),
            temperature=0.3,
        )

        default_day = int(ui_snapshot.get("lead_time_day", 1) or 1)

        for _attempt in range(5):
            try:
                response_stream = await self.client.aio.models.generate_content_stream(
                    model=model_name,
                    contents=contents,
                    config=gen_cfg,
                )
                model_parts: list[types.Part] = []
                tool_parts: list[types.Part] = []

                async for chunk in response_stream:
                    for cand in getattr(chunk, "candidates", None) or []:
                        content = getattr(cand, "content", None)
                        for part in getattr(content, "parts", None) or []:
                            model_parts.append(part)
                            txt = getattr(part, "text", None)
                            if txt and not getattr(part, "thought", False):
                                yield "data: " + json.dumps({"type": "token", "content": txt}) + "\n\n"
                    if chunk.function_calls:
                        for fc in chunk.function_calls:
                            args = dict(fc.args or {})
                            yield "data: " + json.dumps({"type": "tool_start", "name": fc.name, "args": args}) + "\n\n"

                            result: dict | list = {"error": "Tool not implemented"}
                            try:
                                arg_run_id = str(args.get("run_id") or run_id)
                                if fc.name == "get_run_summary":
                                    result = self._get_run_summary(arg_run_id)
                                elif fc.name == "get_hotspots":
                                    result = self._get_hotspots(
                                        arg_run_id,
                                        int(args.get("day", default_day)),
                                        int(args.get("top_k", 5)),
                                        float(args.get("threshold", 0.3)),
                                    )
                                elif fc.name == "get_region_stats":
                                    result = self._get_region_stats(
                                        arg_run_id,
                                        int(args.get("day", default_day)),
                                        list(args.get("bbox", [68.0, 6.0, 99.75, 37.75])),
                                    )
                                elif fc.name == "get_attribution":
                                    result = self._get_attribution(
                                        arg_run_id,
                                        float(args["lat"]),
                                        float(args["lon"]),
                                        int(args.get("day", default_day)),
                                    )
                                elif fc.name == "compare_days":
                                    result = self._compare_days(
                                        arg_run_id,
                                        int(args["day_a"]),
                                        int(args["day_b"]),
                                        args.get("bbox"),
                                    )
                                elif fc.name == "fly_to":
                                    result = chat_tools.fly_to(
                                        float(args["lat"]),
                                        float(args["lon"]),
                                        float(args.get("zoom", 6.0)),
                                    )
                                    yield "data: " + json.dumps(
                                        {"type": "ui_action", "action": result["_ui_action"], "params": result["params"]}
                                    ) + "\n\n"
                                    result = {"status": "ui_updated"}
                                elif hasattr(chat_tools, fc.name):
                                    result = getattr(chat_tools, fc.name)(**args)
                                    if "_ui_action" in result:
                                        yield "data: " + json.dumps(
                                            {"type": "ui_action", "action": result["_ui_action"], "params": result["params"]}
                                        ) + "\n\n"
                                        result = {"status": "ui_updated"}
                            except Exception as e:
                                result = {"error": str(e)}

                            yield "data: " + json.dumps(
                                {"type": "tool_end", "name": fc.name, "result_summary": str(result)[:100]}
                            ) + "\n\n"

                            tool_parts.append(
                                types.Part.from_function_response(name=fc.name, response={"result": result})
                            )

                if not tool_parts:
                    break
                if model_parts:
                    contents.append(types.Content(role="model", parts=model_parts))
                contents.append(types.Content(role="user", parts=tool_parts))

            except Exception as e:
                yield "data: " + json.dumps({"type": "error", "content": str(e)}) + "\n\n"
                break

        yield "data: " + json.dumps({"type": "done"}) + "\n\n"
