"""Minimal test for LayerNormalization implementation."""

import tempfile
import os

from jaxonnxruntime import backend as jax_backend
import numpy as np
import torch
import onnx


class Norm(torch.nn.Module):

    def forward(self, x):
        return torch.layer_norm(x, (3,))


def main():
    """main function."""

    def create_model(
        model: torch.nn.Module,
        input: torch.Tensor,
        output_names: list[str],
        dump_path: str,
    ):
        """Create an instance of the model and export it to ONNX graph format, with dynamic size for the data."""

        torch.onnx.export(
            model,
            (input,),
            dump_path,
            input_names=["x"],
            output_names=output_names,
            dynamic_axes={"x": {0: "array_length_x"}},
        )

    sample_x = torch.arange(6, dtype=torch.float32).reshape((2, 3))
    with tempfile.TemporaryDirectory() as dir_:
        path = os.path.join(dir_, ".model.onnx")
        create_model(Norm(), sample_x, ["z"], path)
        onnx_model = onnx.load(path)

    backend_rep = jax_backend.BackendRep(onnx_model)

    def run(x: np.array) -> np.array:
        (z,) = backend_rep.run({"x": x})
        return z

    print(Norm()(sample_x))
    print(run(x=np.float32([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])))


if __name__ == "__main__":
    main()
