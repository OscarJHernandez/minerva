"""Measure full and compact conversation GETs with a repeated synthetic tool turn in memory."""

import argparse
import statistics
import time
import uuid

from fastapi.testclient import TestClient
from minerva_api.db import ChatMessage
from minerva_api.main import create_app
from minerva_api.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(args.turns, args.repeat) < 1:
        parser.error("turns and repeat must be positive")
    settings = Settings(
        _env_file=None,
        env="development",
        database_url="sqlite+pysqlite:///:memory:",
        llm_mode="scripted",
        agent_routing=False,
    )
    app = create_app(settings, create_tables=True)
    with TestClient(app) as client:
        client.post(
            "/v1/auth/register", json={"email": "bench@example.com", "password": uuid.uuid4().hex}
        ).raise_for_status()
        root = "/v1/chat/conversations"
        cid = client.post(root, json={}).raise_for_status().json()["id"]
        url = f"{root}/{cid}"
        client.post(
            url + "/messages", json={"content": r"simplify $\frac{x^2-1}{x-1}$"}
        ).raise_for_status()
        pair = client.get(url).raise_for_status().json()["messages"]
        if len(pair) != 2 or not pair[1]["content"].get("trace"):
            raise RuntimeError("The scripted turn did not produce a tool trace")
        with app.state.session_factory() as session:
            for _ in range(args.turns - 1):
                for message in pair:
                    session.add(
                        ChatMessage(
                            conversation_id=uuid.UUID(cid),
                            role=message["role"],
                            content=message["content"],
                        )
                    )
            session.commit()
        for compact in (False, True):
            samples = []
            for _ in range(args.repeat + 1):
                start = time.perf_counter()
                response = client.get(url, params={"compact": compact}).raise_for_status()
                samples.append(1000 * (time.perf_counter() - start))
            print(
                f"{args.turns} turns, compact={compact}: {len(response.content):,} bytes, median {statistics.median(samples[1:]):.1f} ms ({args.repeat} warm GETs)"
            )


if __name__ == "__main__":
    main()
