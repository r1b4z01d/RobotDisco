"""Skills: what the robot can be asked to do, and how well it does it. One record per skill for the Skills view.

Pure: `build` takes what the console already lists (datasets, models, eval runs, the landmarks with their tasks, the
checkpoint being served) and ties them together by the one thing they share, the instruction ("place tigger in bed"):

- a dataset records it as its task; a model is trained on a dataset; an eval run notes the instruction and the model
- a landmark's task ("Robot Disco, pickup tigger") names the instruction and the model that a spoken request runs:
  that model is the skill's deployed one. Nothing is guessed: a skill no landmark asks for has no deployed model.

The success rate is runs passed over runs made, with the count beside it, and says how many of the runs were judged
by a person: a run scores itself by how it ended, and a grasp of thin air ends like a real one.
"""
from __future__ import annotations

from typing import Optional

HISTORY = 24          # the last runs shown as a row of pass / fail marks


def key_of(text) -> str:
    """Two spellings of one instruction are one skill: case and spacing do not count."""
    return " ".join(str(text or "").casefold().split())


def _rate(runs: list) -> Optional[dict]:
    episodes = sum(int(r.get("episodes") or 1) for r in runs)
    if not episodes:
        return None
    successes = sum(int(r.get("successes") or 0) for r in runs)
    judged = sum(1 for r in runs if r.get("judged"))
    return {"successes": successes, "episodes": episodes, "pct": round(100.0 * successes / episodes), "runs": len(runs),
            "judged": judged, "self_scored": len(runs) - judged}


def build(datasets: list, models: list, evals: list, landmarks: list, served: str = "") -> dict:
    skills: dict = {}

    def skill(text) -> Optional[dict]:
        k = key_of(text)
        if not k:
            return None
        return skills.setdefault(k, {"key": k, "instruction": str(text).strip(), "name": str(text).strip(), "asked": [], "datasets": [],
                                     "models": {}, "runs": []})

    for lm in landmarks or []:
        for t in lm.get("tasks") or []:
            s = skill(t.get("task") or t.get("name"))
            if s:
                s["asked"].append({"say": t.get("name") or "", "landmark": lm.get("name") or "", "landmark_id": lm.get("id") or "", "model": t.get("model") or ""})
    by_dataset: dict = {}
    for d in datasets or []:
        for task in d.get("tasks") or []:
            s = skill(task)
            if s:
                s["datasets"].append({"name": d["name"], "episodes": d.get("episodes") or 0})
                by_dataset.setdefault(d["name"], []).append(s)
    by_model: dict = {}
    for m in models or []:
        ds = str(m.get("dataset") or "").split("/")[-1]
        for s in by_dataset.get(ds, []):
            s["models"][m["name"]] = {"name": m["name"], "policy": m.get("policy") or "", "status": m.get("status") or "", "dataset": ds}
            by_model.setdefault(m["name"], []).append(s)
    unassigned = 0
    for e in evals or []:
        s = skill(e.get("task"))
        if not s:
            unassigned += 1
            continue
        s["runs"].append(e)
        name = e.get("model") or ""
        if name and name not in s["models"]:                 # a model run on this skill that was trained on other data, or is gone
            s["models"][name] = {"name": name, "policy": e.get("backend") or "", "status": "", "dataset": ""}

    out = []
    for s in skills.values():
        runs = sorted(s["runs"], key=lambda r: r.get("created") or 0)
        asked = s["asked"]
        deployed = None
        if asked:
            first = asked[0]
            s["name"] = first["say"] or s["name"]
            deployed = {"model": first["model"], "landmark": first["landmark"],
                        "serving_now": bool(first["model"]) and first["model"] in str(served or "").split("/")}
            if first["model"] and first["model"] not in s["models"]:
                s["models"][first["model"]] = {"name": first["model"], "policy": "", "status": "", "dataset": ""}
        models_out = []
        for m in s["models"].values():
            mine = [r for r in runs if (r.get("model") or "") == m["name"]]
            models_out.append({**m, "rate": _rate(mine), "deployed": bool(deployed and deployed["model"] == m["name"]),
                               "last_run": max((r.get("created") or 0 for r in mine), default=0)})
        models_out.sort(key=lambda m: (not m["deployed"], -(m["last_run"] or 0), m["name"]))
        # the big number: the deployed model's runs when there is one and it has been run, else every run of the skill
        of_deployed = [r for r in runs if deployed and (r.get("model") or "") == deployed["model"]]
        rate = _rate(of_deployed) if of_deployed else _rate(runs)
        if rate:
            rate["of"] = "deployed" if of_deployed else "all"
        shown = of_deployed or runs
        out.append({
            "key": s["key"], "name": s["name"], "instruction": s["instruction"], "asked": asked, "deployed": deployed, "rate": rate,
            "history": [{"name": r.get("name"), "created": r.get("created"), "model": r.get("model") or "", "judged": bool(r.get("judged")),
                         "episodes": int(r.get("episodes") or 1), "successes": int(r.get("successes") or 0)} for r in shown[-HISTORY:]],
            "datasets": s["datasets"], "episodes": sum(d["episodes"] for d in s["datasets"]), "models": models_out,
            "runs": len(runs), "last_run": max((r.get("created") or 0 for r in runs), default=0),
            "stage": "in use" if asked else "trained" if any(m["status"] == "done" for m in models_out) else "data only" if s["datasets"] else "runs only",
        })
    out.sort(key=lambda s: (not s["asked"], -(s["last_run"] or 0), s["name"]))
    return {"skills": out, "evals_without_task": unassigned, "served": str(served or "")}
