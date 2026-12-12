"""Serve the review on loopback. Only explicit routes can access review data."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import pandas as pd

from src.classical_models import write_json
from src.data_loader import PROJECT_ROOT, load_config
from src.evaluation import read_json, require, verify_hash
from src.hard_examples import EXPOSURE, stage_a_digest, strict_object, text_digest, validate_response, validate_state
from src.review_ui import gallery_page


class ReviewStore:
    def __init__(self, directory):
        self.directory = directory
        self.progress = directory / "review_progress.json"
        metadata = read_json(directory / "hard_example_metadata.json")
        mapping = directory / "review_id_mapping.csv"
        self.mapping_hash = metadata["mapping_sha256"]
        verify_hash(mapping, self.mapping_hash)
        frame = pd.read_csv(mapping)
        self.ids = frame["review_id"].tolist()
        self.labels = dict(zip(self.ids, frame["original_label"]))
        self.image_hashes = metadata["image_sha256"]
        require(len(self.ids) == len(self.labels) == metadata["h3_plus_count"]
                and set(self.ids) == set(self.image_hashes), "Invalid review packet")
        for key in self.ids:
            verify_hash(self.image_path(key), self.image_hashes[key])

    def image_path(self, key):
        return self.directory / "blind_images" / f"{key}.png"

    def read(self):
        if self.progress.exists():
            state = json.loads(self.progress.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
        else:
            state = dict(mapping_sha256=self.mapping_hash, stage_a={}, stage_b={}, prior_exposure="",
                         stage_a_sha256=None, stage_b_sha256=None, finalized=False)
        validate_state(state, self.ids, self.mapping_hash)
        return state

    def save(self, state):
        validate_state(state, self.ids, self.mapping_hash)
        write_json(self.progress, state)

    def respond(self, state, stage, key, response):
        if stage == "a":
            require(state["stage_a_sha256"] is None, "Stage A is locked")
        else:
            require(state["stage_a_sha256"] is not None, "Complete and lock Stage A first")
            require(not state["finalized"], "Stage B is finalized")
        validate_response(response, stage)
        state[f"stage_{stage}"][key] = response
        self.save(state)

    def finish(self, state, stage, body):
        if stage == "a":
            require(state["stage_a_sha256"] is None, "Stage A is already locked")
            require(set(state["stage_a"]) == set(self.ids), "Save all Stage A responses first")
            require(set(body) == {"prior_exposure"} and body["prior_exposure"] in EXPOSURE, "Declare prior exposure")
            state["prior_exposure"] = body["prior_exposure"]
            state["stage_a_sha256"] = stage_a_digest(state)
        else:
            require(not body and not state["finalized"], "Stage B is already finalized or the request is invalid")
            require(state["stage_a_sha256"] is not None and set(state["stage_b"]) == set(self.ids), "Finish both stages first")
            state["stage_b_sha256"] = text_digest(state["stage_b"])
            state["finalized"] = True
        self.save(state)


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_bytes(self, status, data, kind, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def reply(self, body, status=200, filename=None):
            self.send_bytes(status, json.dumps(body, ensure_ascii=False).encode(), "application/json; charset=utf-8", filename)

        def dispatch(self, post):
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host:
                return self.reply({"error": "Use the printed loopback address"}, 403)
            if post and (self.headers.get("X-Review-Request") != "1"
                         or self.headers.get_content_type() != "application/json"
                         or self.headers.get("Origin") not in (None, f"http://{host}")):
                return self.reply({"error": "Invalid local review request"}, 403)
            path = urlsplit(self.path).path
            parts = path.split("/")[1:]
            state = store.read()
            locked = state["stage_a_sha256"] is not None
            if post:
                size = int(self.headers.get("Content-Length", "0"))
                require(0 < size <= 16384, "Invalid response size")
                body = json.loads(self.rfile.read(size), object_pairs_hook=strict_object)
                require(isinstance(body, dict), "Expected a response object")
                if len(parts) == 3 and parts[:2] == ["api", "finish"] and parts[2] in ("a", "b"):
                    store.finish(state, parts[2], body)
                    return self.reply({"saved": True})
                if len(parts) == 3 and parts[0] == "api" and parts[1] in ("a", "b") and parts[2] in store.labels:
                    store.respond(state, parts[1], parts[2], body)
                    return self.reply({"saved": True})
            else:
                if path in ("/", "/stage-a", "/stage-b"):
                    if path == "/stage-b" and not locked:
                        return self.reply({"error": "Complete and lock Stage A first"}, 403)
                    stage = "b" if path == "/stage-b" else "a"
                    page = (store.directory / f"review_stage_{stage}.html").read_bytes()
                    return self.send_bytes(200, page, "text/html; charset=utf-8")
                if path == "/gallery":
                    return self.send_bytes(200, gallery_page(store.ids).encode(), "text/html; charset=utf-8")
                if len(parts) == 2 and parts[0] == "image" and parts[1].endswith(".png"):
                    key = parts[1][:-4]
                    if key in store.labels:
                        image = store.image_path(key)
                        verify_hash(image, store.image_hashes[key])
                        return self.send_bytes(200, image.read_bytes(), "image/png")
                if path == "/api/status":
                    return self.reply(dict(ids=store.ids, saved={s: list(state[f"stage_{s}"]) for s in ("a", "b")},
                                           locked=locked, finalized=state["finalized"], prior_exposure=state["prior_exposure"]))
                if len(parts) == 3 and parts[0] == "api" and parts[1] in ("a", "b") and parts[2] in store.labels:
                    _, stage, key = parts
                    response = {"response": state[f"stage_{stage}"].get(key)}
                    if stage == "b":
                        if not locked:
                            return self.reply({"error": "Complete and lock Stage A first"}, 403)
                        response.update(original_label=int(store.labels[key]), stage_a=state["stage_a"][key])
                    return self.reply(response)
                if path == "/export":
                    if not state["finalized"]:
                        return self.reply({"error": "Finalize Stage B first"}, 403)
                    return self.reply(state, filename="completed_annotations.json")
            return self.reply({"error": "Route not found"}, 404)

        def handle_request(self, post):
            try:
                self.dispatch(post)
            except ValueError as error:
                self.reply({"error": str(error)}, 400)

        def do_GET(self):
            self.handle_request(False)

        def do_POST(self):
            self.handle_request(True)

    return Handler


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=config["hard_examples"]["review_port"])
    args = parser.parse_args()
    store = ReviewStore(PROJECT_ROOT / config["paths"]["annotations"])
    store.read()
    with HTTPServer(("127.0.0.1", args.port), make_handler(store)) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/stage-a", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
