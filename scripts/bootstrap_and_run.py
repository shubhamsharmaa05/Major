"""Cloud backend bootstrapper: ensures HotpotQA index exists, then starts Uvicorn."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bootstrap")

ROOT = Path(__file__).resolve().parents[1]


def ensure_dataset(data_path: Path) -> None:
    if data_path.exists() and data_path.stat().st_size > 0:
        log.info("Dataset found at %s", data_path)
        return

    log.info("Downloading HotpotQA distractor validation split from HuggingFace...")
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    files = [
        f
        for f in HfApi().list_repo_files("hotpotqa/hotpot_qa", repo_type="dataset")
        if "distractor/validation" in f
    ]
    paths = [hf_hub_download("hotpotqa/hotpot_qa", f, repo_type="dataset") for f in files]
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    out = [
        dict(
            _id=r["id"],
            question=r["question"],
            answer=r["answer"],
            type=r["type"],
            level=r["level"],
            supporting_facts=[
                [t, int(s)]
                for t, s in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"])
            ],
            context=[
                [t, list(s)]
                for t, s in zip(r["context"]["title"], r["context"]["sentences"])
            ],
        )
        for _, r in df.iterrows()
    ]
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    log.info("Saved %d HotpotQA questions to %s", len(out), data_path)


def ensure_index(work_dir: Path, data_path: Path) -> None:
    index_path = work_dir / "index.pkl"
    if index_path.exists() and index_path.stat().st_size > 0:
        log.info("Existing index found at %s", index_path)
        return

    ws_path = work_dir / "working_set.json"
    if not ws_path.exists():
        ensure_dataset(data_path)

    log.info("Building knowledge graph and embedding index in %s...", work_dir)
    env = dict(os.environ)
    env["GRAPHRAG_DIR"] = str(work_dir)
    env["HOTPOT_JSON"] = str(data_path)
    subprocess.run([sys.executable, str(ROOT / "graphrag_full.py"), "build"], cwd=str(ROOT), env=env, check=True)

    if os.environ.get("AUTO_MOCK_REPORT", "").lower() in ("1", "true", "yes"):
        log.info("AUTO_MOCK_REPORT enabled -> running mock retrieval evaluation report...")
        subprocess.run(
            [sys.executable, str(ROOT / "graphrag_full.py"), "run", "--llm", "mock"],
            cwd=str(ROOT),
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "graphrag_full.py"), "report", "--llm", "mock"],
            cwd=str(ROOT),
            env=env,
            check=True,
        )


def main() -> None:
    default_work = "/data/graphrag_work" if Path("/data").exists() and os.access("/data", os.W_OK) else str(ROOT / "graphrag_work")
    work_dir = Path(os.environ.get("GRAPHRAG_DIR", default_work))
    data_path = Path(os.environ.get("HOTPOT_JSON", str(ROOT / "hotpot_dev_distractor_v1.json")))
    work_dir.mkdir(parents=True, exist_ok=True)

    os.environ["GRAPHRAG_DIR"] = str(work_dir)
    os.environ["HOTPOT_JSON"] = str(data_path)

    ensure_index(work_dir, data_path)

    port = int(os.environ.get("PORT", "7860"))
    log.info("Starting FastAPI backend on 0.0.0.0:%d (GRAPHRAG_DIR=%s)", port, work_dir)
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
