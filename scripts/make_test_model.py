"""Builds test/fixtures/model.onnx: a tiny stand-in with the same inputs/outputs as the real detector
(input_ids, attention_mask -> logits [1, 2]). Its scores are meaningless; it only tests the pipeline."""
import onnx
from onnx import helper, TensorProto as T

ids = helper.make_tensor_value_info("input_ids", T.INT64, [1, "n"])
mask = helper.make_tensor_value_info("attention_mask", T.INT64, [1, "n"])
out = helper.make_tensor_value_info("logits", T.FLOAT, [1, 2])
nodes = [
    helper.make_node("Cast", ["input_ids"], ["f"], to=T.FLOAT),
    helper.make_node("Cast", ["attention_mask"], ["mf"], to=T.FLOAT),
    helper.make_node("Mul", ["f", "mf"], ["fm"]),
    helper.make_node("ReduceMean", ["fm"], ["m"], keepdims=1),
    helper.make_node("Sub", ["m", "c"], ["d"]),
    helper.make_node("Div", ["d", "s"], ["ai"]),
    helper.make_node("Mul", ["ai", "zero"], ["hu"]),
    helper.make_node("Concat", ["hu", "ai"], ["logits"], axis=1),
]
inits = [
    helper.make_tensor("c", T.FLOAT, [], [8000.0]),
    helper.make_tensor("s", T.FLOAT, [], [3000.0]),
    helper.make_tensor("zero", T.FLOAT, [], [0.0]),
]
model = helper.make_model(helper.make_graph(nodes, "stand_in", [ids, mask], [out], inits), opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "test/fixtures/model.onnx")
print("wrote test/fixtures/model.onnx")
