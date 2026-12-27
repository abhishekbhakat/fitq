# SPDX-License-Identifier: Apache-2.0
"""An indexed Muse Glimmer backbone with opaque companion files."""
import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize
from fitq.convert.sources import ids_sha256
from fitq.format.header import HxFormatError, source_files_meta
from fitq.headless import CALIBRATION, EXTENSION, INDEX, describe_source, publish_sidecars
from fitq.verify import VerifyError, verify_target

SIDECARS = ("classifier.safetensors", "labels.json")
SHARD = "backbone-tensors.safetensors"


@pytest.fixture
def backbone(tmp_path):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

    root = tmp_path / "bf16"
    root.mkdir()
    cfg = MuseGlimmerConfig(text_config=dict(
        hidden_size=128, intermediate_size=256, vocab_size=256,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        num_hidden_layers=1, layer_types=["full_attention"], layer_rope_theta=[0],
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    ))
    cfg.save_pretrained(root)
    torch.manual_seed(14)
    ref = MuseGlimmerTextModel(cfg.text_config).eval().to(torch.bfloat16)
    weights = {"model.language_model." + k: v for k, v in ref.state_dict().items()}
    save_file(weights, root / SHARD)
    (root / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(weights, SHARD)}))
    save_file({"classes": torch.randn(3, 7, dtype=torch.float16)}, root / SIDECARS[0])
    (root / SIDECARS[1]).write_bytes(b'{"labels": ["yes", "no"]}\n')
    (root / "tokenizer.json").write_bytes(b"{}\n")  # prepacked calibration needs no tokenizer execution
    for dirname in ("vision", "extensions"):
        (root / dirname).mkdir()
        (root / dirname / "unused.txt").write_text("should not be copied")

    calib = tmp_path / "calib"
    calib.mkdir()
    ids = torch.randint(3, 256, (8, 32))
    torch.save(ids, calib / "tokens.pt")
    (calib / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": "headless-fixture", "rows": 8, "base_rows": 8, "seq_len": 32,
        "files": {"tokens.pt": {"ids_sha256": ids_sha256(ids)}},
    }))
    return root, calib


def _args(root, calib, tmp_path, device, bits="6"):
    widths = ["--role-widths", "core=8"] if bits == "8" else ["--bits", bits]
    sidecars = [arg for name in SIDECARS for arg in ("--preserve-sidecar", name)]
    return [str(root), str(tmp_path / "out"), "--work", str(tmp_path / "work"), "--headless-backbone",
            *sidecars, *widths, "--calib", str(calib), "--device", device, "--threads", "1", "--yes"]


def test_headless_plan_has_no_output_gradient_stages(backbone, tmp_path, capsys):
    root, calib = backbone
    args = _args(root, calib, tmp_path, "cpu")
    args[args.index("--bits")] = "--bpw"
    assert quantize.main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["headless_backbone"] == describe_source(root, SIDECARS)
    assert plan["vision"] == plan["mtp"] == "omit"
    assert [s["name"] for s in plan["stages"]] == ["convert", "verify"]
    argv = plan["stages"][0]["argv"]
    assert "--headless-backbone" in argv and "--hout" not in argv
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--preserve-sidecar"] == list(SIDECARS)
    assert argv[argv.index("--rounding") + 1] == "onesided"
    assert quantize.main([*args, "--eval", "--dry-run"]) != 0
    assert "does not support" in capsys.readouterr().err
    (root / SIDECARS[1]).write_bytes(b"updated")
    assert quantize.main([*args, "--dry-run"]) == 0
    changed = json.loads(capsys.readouterr().out)
    assert quantize.plan_signature(changed) != quantize.plan_signature(plan)


def test_sidecars_require_headless_mode(backbone, tmp_path, capsys):
    root, calib = backbone
    args = _args(root, calib, tmp_path, "cpu")
    args.remove("--headless-backbone")
    assert quantize.main([*args, "--dry-run"]) == 2
    assert "--preserve-sidecar requires --headless-backbone" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["../outside", "sub/file", r"sub\file", ".", "..", "/absolute", "C:drive"])
def test_rejects_paths(backbone, name):
    root, _ = backbone
    with pytest.raises(ValueError, match="invalid sidecar basename"):
        describe_source(root, [name])


@pytest.mark.parametrize("name", ["config.json", "Tokenizer.JSON", "fitq_manifest.json", "fitq_manifest.json.sha256",
                                  "fitq_stats.json", INDEX, "model.safetensors", "model-00001-of-00006.safetensors",
                                  "legacy.fitq", "model.safetensors.partial"])
def test_rejects_reserved_outputs(backbone, name):
    root, _ = backbone
    with pytest.raises(ValueError, match="reserved sidecar basename"):
        describe_source(root, [name])


def test_rejects_source_shard_collision(backbone):
    root, _ = backbone
    with pytest.raises(ValueError, match="collides with a checkpoint shard"):
        describe_source(root, [SHARD])


def test_rejects_symlink_and_directory(backbone):
    root, _ = backbone
    link = root / "link.json"
    link.symlink_to(root / SIDECARS[1])
    directory = root / "folder.json"
    directory.mkdir()
    for path in (link, directory):
        with pytest.raises(ValueError, match="must be a regular file"):
            describe_source(root, [path.name])


def test_rejects_missing_and_duplicate_sidecars(backbone):
    root, _ = backbone
    with pytest.raises(FileNotFoundError, match="missing.json"):
        describe_source(root, ["missing.json"])
    with pytest.raises(ValueError, match="duplicate sidecar basename"):
        describe_source(root, [SIDECARS[1], SIDECARS[1].upper()])


@pytest.mark.parametrize("change", ["head", "tied", "quantized"])
def test_rejects_non_headless_sources(backbone, change):
    root, _ = backbone
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    if change == "head":
        map_path = root / INDEX
        index = json.loads(map_path.read_bytes())
        index["weight_map"]["lm_head.weight"] = SHARD
        map_path.write_text(json.dumps(index))
    elif change == "tied":
        cfg["text_config"]["tie_word_embeddings"] = True
    else:
        cfg["quantization_config"] = {"quant_method": "anything"}
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="--headless-backbone requires"):
        describe_source(root)


def test_explicit_sidecar_has_one_copy_path(backbone):
    root, _ = backbone
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    cfg["auto_map"] = {"AutoModel": "modeling_local.CustomModel"}
    cfg_path.write_text(json.dumps(cfg))
    (root / "modeling_local.py").write_text("class CustomModel: pass\n")
    (root / "companion.py").write_text("LABELS = [1, 2]\n")
    desc = describe_source(root, ["companion.py"])
    stock = source_files_meta(root, exclude_files=tuple(desc["sidecars"]))
    assert set(stock) == {"config.json", "modeling_local.py", "tokenizer.json"}


def test_no_partial_sidecar_if_source_changed(backbone, tmp_path):
    root, _ = backbone
    name = SIDECARS[1]
    desc = describe_source(root, [name])
    (root / name).write_bytes(b"changed")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(HxFormatError, match="sidecar changed during conversion"):
        publish_sidecars(root, dest, desc)
    assert list(dest.iterdir()) == []


@pytest.mark.parametrize(("device", "bits", "kind"), [
    pytest.param("cuda:0", "6", "packed", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ("cpu", "8", "plain8"),
])
def test_headless_packs_and_verifies(backbone, tmp_path, device, bits, kind):
    root, calib = backbone
    assert quantize.main(_args(root, calib, tmp_path, device, bits=bits)) == 0
    out = tmp_path / "out"
    for name in SIDECARS:
        assert (out / name).read_bytes() == (root / name).read_bytes()
    assert not (out / "vision").exists() and not (out / "extensions").exists()
    meta = json.loads((out / "fitq_manifest.json").read_bytes())
    ext = meta["meta"]["optional_extensions"][EXTENSION]
    assert ext["calibration"] == CALIBRATION
    for name in SIDECARS:
        assert ext["sidecars"][name] == hashlib.sha256((root / name).read_bytes()).hexdigest()
        assert name not in meta["meta"]["source_files"]
    assert "lm_head.weight" not in meta["tensors"]
    assert meta["tensors"]["model.language_model.layers.0.mlp.down_proj.weight"]["kind"] == kind
    assert verify_target(out)["ok"]
    for name in SIDECARS:
        sidecar = out / name
        payload = sidecar.read_bytes()
        sidecar.write_bytes(b"corrupt")
        with pytest.raises(VerifyError, match=f"{name}: sidecar SHA-256 mismatch"):
            verify_target(out)
        sidecar.write_bytes(payload)
