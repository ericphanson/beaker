"""The heads inside the ONNX file must answer like the ones that were trained."""

import numpy as np
import onnx
import onnxruntime
import pytest
from add_heads import add_heads
from features import GRID, MAPS, WIDTHS, describe
from heads import HABITATS, POSES, fit, name_of
from onnx import TensorProto, helper


def detector() -> onnx.ModelProto:
    """Only the outputs and inner tensors that the heads read, as inputs."""
    shapes = {"boxes": [1, 300, 4], "logits": [1, 300, 4]}
    shapes |= {MAPS[name]: [1, GRID, GRID, WIDTHS[name]] for name in ("b9", "b12")}
    shapes[MAPS["map"]] = [1, WIDTHS["map"], GRID, GRID]
    inputs = [
        helper.make_tensor_value_info(k, TensorProto.FLOAT, v)
        for k, v in shapes.items()
    ]
    model = helper.make_model(
        helper.make_graph([], "detector", inputs, []),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    model.metadata_props.add(key="beaker.name", value="old")
    return model


def outputs(chance: np.random.Generator) -> dict[str, np.ndarray]:
    middle, size = chance.uniform(0, 1, (300, 2)), chance.uniform(0.005, 0.5, (300, 2))
    logits = chance.normal(-3, 2, (300, 4))
    found = {
        "boxes": np.concatenate([middle, size], 1),
        "logits": logits,
        "b9": chance.normal(size=(GRID, GRID, 384)),
        "b12": chance.normal(size=(GRID, GRID, 384)),
        "map": chance.normal(size=(256, GRID, GRID)),
    }
    return {k: v[None].astype(np.float32) for k, v in found.items()}


@pytest.mark.parametrize("hidden", [0, 16])
@pytest.mark.parametrize("habitat", ["all:b9", "all:b9+map"])
def test_same_answers_as_in_training(hidden, habitat, monkeypatch):
    chance = np.random.default_rng(0)
    tensors = outputs(chance)
    # Birds and scene as features.py describes them; the queries it does not need stay out.
    monkeypatch.setattr("features.MAPS", {k: MAPS[k] for k in ("b9", "b12", "map")})
    monkeypatch.setattr("features.QUERIES", {})
    seen = describe(tensors, most=300)
    assert 5 < len(seen["scores"]) < 300
    inputs = {"pose": "box+ring+below+above+beside:b9+b12", "habitat": habitat}
    heads, expected = {}, {}
    for task, classes in (("pose", POSES), ("habitat", HABITATS)):
        regions, maps = inputs[task].split(":")
        x = np.concatenate(
            [seen[f"{r}_{m}"] for r in regions.split("+") for m in maps.split("+")], 1
        )
        rows = x[chance.integers(0, len(x), 60)] + chance.normal(size=(60, x.shape[1]))
        y = np.eye(len(classes))[chance.integers(0, len(classes), 60)]
        [head] = fit(rows, y, np.ones(60), (1e-2,), hidden)
        expected[task] = head(x)
        heads |= {
            f"{task}_inputs": np.array(inputs[task]),
            f"{task}_classes": np.array(classes),
            f"{task}_mean": head.mean.cpu().numpy(),
            f"{task}_scale": head.scale.cpu().numpy(),
        }
        for k, (weight, bias) in enumerate(head.layers):
            heads[f"{task}_weight{k}"] = weight.cpu().numpy()
            heads[f"{task}_bias{k}"] = bias.cpu().numpy()

    model = detector()
    choices = {
        "pose": {"threshold": 0.5, "flight_threshold": 0.6},
        "habitat": {"threshold": 0.4},
    }
    add_heads(model, heads, choices, {"beaker.name": "new"})
    onnx.checker.check_model(model)
    session = onnxruntime.InferenceSession(model.SerializeToString())
    feed = {MAPS.get(name, name): value for name, value in tensors.items()}
    feed = {i.name: feed[i.name] for i in session.get_inputs()}
    pose, scene = session.run(["pose", "habitat"], feed)

    half = tensors["boxes"][0, :, 2:] / 2
    low = np.clip(tensors["boxes"][0, :, :2] - half, 0, 1)
    for bird, box in enumerate(seen["boxes"]):
        query = np.abs(low - box[:2]).sum(1).argmin()
        np.testing.assert_allclose(pose[0, query], expected["pose"][bird], atol=2e-4)
    np.testing.assert_allclose(scene, expected["habitat"], atol=2e-4)
    facts = {p.key: p.value for p in model.metadata_props}
    assert facts["beaker.name"] == "new"
    assert facts["beaker.pose"].split(",") == [name_of(c) for c in POSES]
    assert facts["beaker.pose_hidden"] == "in_hand"
    assert facts["beaker.pose_threshold"] == "0.5"
    assert facts["beaker.pose_flying_threshold"] == "0.6"
    assert facts["beaker.habitat_hidden"] == "sky,captive,no_scene"
    assert facts["beaker.habitat_threshold"] == "0.4"
