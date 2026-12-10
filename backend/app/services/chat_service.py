import json
import asyncio
from pathlib import Path
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import get_settings
from app.services.run_service import RunService, bbox_to_slices, grid_stats
from app.services import chat_tools
from app.constants import VAR_CODES

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "aether_system.md"

class ChatAgent:
    def __init__(self, svc: RunService, client: genai.Client):
        self.svc = svc
        self.client = client
        self.settings = get_settings()
        
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            self.system_prompt_template = f.read()
            
    def _get_provenance(self, run_id: str) -> str:
        doc = self.svc.run_document(run_id) if hasattr(self.svc, "run_document") else {}
        source = doc.get("source_model", "SYNTHETIC")
        cal = " with Platt calibration" if getattr(self.svc.runner, "calibrator", None) and self.svc.runner.calibrator.is_active else ""
        if "real" in self.settings.MODEL_WEIGHTS_PATH and source == "GFS":
            return f"Real NOAA GFSv16 operational cycle evaluated by trained BustNet (2021-2023 GFSv16 + ARCO-ERA5{cal})."
        if "real" in self.settings.MODEL_WEIGHTS_PATH:
            return f"Synthetic demo input grid evaluated by trained BustNet (2021-2023 GFSv16 + ARCO-ERA5{cal})."
        return "Synthetic generated data with untrained model weights."

    def build_system_prompt(self, run_id: str) -> str:
        provenance = self._get_provenance(run_id)
        return self.system_prompt_template.replace("{{provenance}}", provenance)

    def _get_run_summary(self, run_id: str) -> dict:
        doc = self.svc.run_document(run_id)
        return {
            "grid": doc["grid"],
            "lead_times": doc["n_lead_times"],
            "variables": doc["variables"],
            "provenance": self._get_provenance(run_id)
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
        
        # Max probability across all variables for that day in the region
        max_prob = 0.0
        for v in range(len(VAR_CODES)):
            p = res.bust[day - 1, v][rows, cols]
            if p.size > 0:
                max_prob = max(max_prob, float(p.max()))
                
        return {"max_bust_probability": max_prob}

    def _get_attribution(self, run_id: str, lat: float, lon: float, day: int) -> dict:
        from app.services.run_service import lat_index, lon_index
        from app.constants import VAR_CODES
        
        res = self.svc.get_result(run_id)
        i, j = lat_index(lat), lon_index(lon)
        
        best_var = "z500"
        best_prob = -1.0
        
        # Find the variable with the highest bust probability at this cell
        for v_idx, var_code in enumerate(VAR_CODES):
            p = float(res.bust[day - 1, v_idx, i, j])
            if p > best_prob:
                best_prob = p
                best_var = var_code
                
        attr = self.svc.attribution(run_id, best_var, day, lat, lon)
        
        # Return a concise summary for the LLM context to avoid context overload
        return {
            "target_variable": best_var,
            "bust_probability": best_prob,
            "top_drivers": [
                {"variable": d["channel_name"], "score": d["score"], "sign": d["sign"]}
                for d in attr["drivers"][:3]  # Only top 3 to keep it concise
            ],
            "narrative": attr["narrative"]
        }

    def _compare_days(self, run_id: str, day_a: int, day_b: int, bbox: list[float] = None) -> dict:
        # Simplified comparison
        return {"trend": "Risk increases slightly" if day_b > day_a else "Risk decreases"}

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
