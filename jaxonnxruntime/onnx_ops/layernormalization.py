# Copyright 2025 The Jaxonnxruntime Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Define ONNX LayerNormalization operator."""
# pylint: disable=unused-argument
# pylint: disable=g-explicit-length-test
from collections.abc import Callable, Sequence
import functools
from typing import Any

import jax
from jax import numpy as jnp
from jaxonnxruntime.core import handler
from jaxonnxruntime.core import onnx_node


# see `onnx.TensorProto` python class, or <https://onnx.ai/ir-py/api/generated/onnx_ir.DataType.html>
__onnx_jax_types: list[tuple[int, jnp.dtype]] = [
  (1, jnp.float32), # onnx FLOAT
  (10, jnp.float16), # onnx FLOAT16
  (11, jnp.float64), # onnx DOUBLE
  (16, jnp.bfloat16), # onnx BFLOAT16
]

def __to_jax_type(onnx_type: int) -> jnp.dtype:
  for onnx, our in __onnx_jax_types:
    if onnx != onnx_type:
      continue
    return our
  
  assert False, f"Non supported {onnx_type}"


@handler.register_op('LayerNormalization')
class LayerNormalization(handler.Handler):
  """Implementation of the ONNX LayerNormalization operator."""

  @classmethod
  def _prepare(
      cls, node: onnx_node.OnnxNode, inputs: Sequence[Any], onnx_jax_impl: Any
  ):
    node.attrs_dict['axis'] = node.attrs.get('axis', -1)
    node.attrs_dict['epsilon'] = node.attrs.get('epsilon', 1e-5)
    node.attrs_dict['stash_type'] = node.attrs.get('stash_type', 1)

  @classmethod
  def version_17(
      cls, node: onnx_node.OnnxNode, inputs: Sequence[Any]
  ) -> Callable[..., Any]:
    """ONNX version_17 LayerNormalization op."""
    cls._prepare(node, inputs, onnx_layernormalization)
    return onnx_layernormalization


@functools.partial(
    jax.jit, static_argnames=('axis', 'epsilon', 'stash_type')
)
def onnx_layernormalization(
    *input_args,
    axis: int,
    epsilon: float,
    stash_type: int,
):
  """https://github.com/onnx/onnx/blob/v1.12.0/docs/Operators.md#LayerNormalization for more details."""
  if len(input_args) == 2:
    x_in, scale_in, b_in = *input_args, jnp.zeros(shape=())
  else:
    x_in, scale_in, b_in = input_args

  orig_type = x_in.dtype

  x, scale, b = (i.astype(__to_jax_type(stash_type)) for i in (x_in, scale_in, b_in))

  axis_norm = tuple(range((axis+x.ndim)%x.ndim, x.ndim))
  mean = jnp.mean(x, axis=axis_norm, keepdims=True)
  var = jnp.var(x, axis=axis_norm, keepdims=True)
  inv_std_dev = jax.lax.rsqrt(var + epsilon)
  normalized = (x - mean) * inv_std_dev
  y = normalized * scale + b

  y_out, mean_out, inv_std_dev_out = (i.astype(orig_type) for i in (y, mean, inv_std_dev))
  return y_out, mean_out, inv_std_dev_out
