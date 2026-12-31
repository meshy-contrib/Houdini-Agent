import os
from pathlib import Path

import pytest

from houdini_agent.meshy import client, config, network_ops


class Response:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.text = ""

    def json(self):
        return self.payload


def test_v2_creation_and_balance(monkeypatch):
    api = client.MeshyClient("test-key")
    sent = []

    def post(url, headers, json, timeout):
        sent.append((url, json))
        version = (Path(__file__).resolve().parent.parent / "VERSION").read_text().strip()
        assert headers["User-Agent"] == "Houdini-Agent/" + version
        return Response({"id": "task-id", "status": "PENDING"}, 202)

    monkeypatch.setattr(client.requests, "post", post)
    assert api.create_image_to_3d("image", should_texture=False) == "task-id"
    api.create_multi_image_to_3d(["image"])
    api.create_retexture("model", text_style_prompt="prompt", enable_original_uv=True)
    api.create_remesh(input_task_id="source")
    api.create_rigging(input_task_id="source")
    api.create_animation("rig", 1)
    api.create_text_to_image("prompt")
    api.create_image_to_image("prompt", ["image"])
    assert [url for url, _ in sent] == [
        config.API_BASE + "/openapi/v2/" + path for path in (
            "image-to-3d", "multi-image-to-3d", "retexture", "remesh",
            "rigging", "animations", "text-to-image", "image-to-image",
        )
    ]
    assert "texture_model" not in sent[0][1] and "enable_pbr" not in sent[0][1]
    assert sent[1][1]["texture_model"] == "meshy-7" and sent[1][1]["should_remesh"]
    assert sent[2][1]["texture_model"] == "meshy-7" and sent[2][1]["uv_mode"] == "preserve"
    assert sent[2][1]["texture_prompt"] == "prompt" and "ai_model" not in sent[2][1]
    assert sent[4][1]["skeleton_template"] == "meshyrig"

    def get(url, **kwargs):
        assert url == config.API_BASE + "/openapi/v2/balance"
        return Response({"balance": 27})

    monkeypatch.setattr(client.requests, "get", get)
    assert api.balance() == 27


def test_v2_get_and_list_tasks(monkeypatch):
    task = {"id": "task-id", "status": "SUCCEEDED",
            "output": {"animation_glb_url": "animation.glb"}}
    sent = []
    responses = iter((task, {"data": [task], "has_more": True},
                      {"data": [], "has_more": False}))

    def get(url, **kwargs):
        sent.append((url, kwargs.get("params")))
        return Response(next(responses))

    monkeypatch.setattr(client.requests, "get", get)
    api = client.MeshyClient("test-key")
    result = api.get_task("animation", "task-id")
    assert result["animation_glb_url"] == "animation.glb"
    assert api.list_tasks("animation", 2, 5, "+created_at") == [result]
    assert api.list_tasks("rigging") == []
    base = config.API_BASE + "/openapi/v2/tasks"
    assert sent == [
        (base + "/task-id", None),
        (base, {"type": "animate", "page_num": 2, "page_size": 5, "sort_by": "+created_at"}),
        (base, {"type": "rig", "page_num": 1, "page_size": 40, "sort_by": "-created_at"}),
    ]


def test_v2_api_errors(monkeypatch):
    api = client.MeshyClient("test-key")
    monkeypatch.setattr(client.requests, "get", lambda *a, **k: Response({"message": "Task not found"}, 404))
    with pytest.raises(client.MeshyError, match="404: Task not found"):
        api.get_task("image-to-3d", "unknown")
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: Response({}, 202))
    with pytest.raises(client.MeshyError, match="任务 ID"):
        api.create_text_to_image("prompt")


def test_normalize_pending_failed_and_legacy_tasks():
    for task in (
        {"id": "pending", "status": "PENDING", "input": None, "output": None},
        {"status": "FAILED", "task_error": {"message": "invalid input"}, "output": None},
        {"id": "legacy", "model_urls": {"glb": "legacy.glb"}},
    ):
        assert client.normalize_task(task) == task


def test_network_downloads_nested_outputs(monkeypatch, tmp_path):
    class Downloader:
        def download(self, url, dest):
            assert url
            return os.path.basename(dest)

    monkeypatch.setattr(config, "assets_dir", lambda tid: str(tmp_path))
    downloader = Downloader()
    assets = {"model_urls": {"glb": "model.glb"}, "texture_urls": [{"base_color": "color.png"}]}
    assert network_ops._download_assets(downloader, {"output": assets}, "3d")["glb"] == "model.glb"
    images = {"output": {"image_urls": ["example.webp"]}}
    assert network_ops._download_image(downloader, images, "image") == "concept.webp"
    rig = {"rigged_character_fbx_url": "rig.fbx", "basic_animations": {"walking_fbx_url": "walk.fbx"}}
    for key in ("output", "result"):
        result = network_ops._download_rig_assets(downloader, {key: rig}, "rig")
        assert result["fbx"] == "rigged.fbx" and result["basic_animations"] == {"walking_fbx": "walking.fbx"}
    anim = {"output": {"animation_fbx_url": "animation.fbx"}}
    assert network_ops._download_anim_assets(downloader, anim, "anim")["fbx"] == "anim.fbx"
    with pytest.raises(client.MeshyError, match="image_urls"):
        network_ops._download_image(downloader, {"output": None}, "image")
