import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def _preload_cuda_libraries():
    cudnn_bin = Path(ort.__file__).resolve().parent.parent / "nvidia" / "cudnn" / "bin"
    if os.name != "nt" or not cudnn_bin.is_dir():
        ort.preload_dlls()
        return

    # cuDNN loads additional engines by name during the first convolution on Windows.
    # Expose its wheel's DLLs on this process's PATH for those delayed loads.
    search_path = os.get_exec_path()
    if str(cudnn_bin) not in search_path:
        os.environ["PATH"] = os.pathsep.join([str(cudnn_bin), *search_path])
    ort.preload_dlls(directory="")


class ONNXRuntime:
    def __init__(self, model_path, input_size, *, use_cuda=True):
        self.model_path = model_path
        self.input_size = input_size
        # Initialize the inference session
        self.session = self.load_session(use_cuda=use_cuda)
        self.input_name = self.session.get_inputs()[0].name
        # Verify inference through a warm-up run
        self.warmup()
        print(f"[INFO] Active device: {self.device}")
    @property
    def device(self):
        if "CUDAExecutionProvider" in self.session.get_providers():
            return "CUDA"
        return "CPU"
    def create_session(self, providers):
        options = ort.SessionOptions()
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers
        )
        # Handle runtime fallback explicitly
        session.disable_fallback()
        return session
    def load_session(self, *, use_cuda=True):
        if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                print("[INFO] Attempting to initialize CUDA...")
                _preload_cuda_libraries()
                session = self.create_session([
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ])
            except Exception as error:
                print(f"[WARNING] CUDA error: {error}")
            else:
                if "CUDAExecutionProvider" not in session.get_providers():
                    print("[WARNING] CUDA could not start. Using the CPU session.")
                return session
        return self.create_session(["CPUExecutionProvider"])

    def inference(self, blob):
        inputs = {self.input_name: blob}
        try:
            return self.session.run(None, inputs)
        except Exception as error:
            if self.device != "CUDA":
                raise
            print(f"[WARNING] CUDA inference failed: {error}")
            print("[INFO] Switching to CPU...")
            self.session = self.create_session(["CPUExecutionProvider"])
            return self.session.run(None, inputs)
    def warmup(self):
        width, height = self.input_size
        dummy_input = np.zeros(
            (1, 3, height, width),
            dtype=np.float32
        )
        self.inference(dummy_input)
