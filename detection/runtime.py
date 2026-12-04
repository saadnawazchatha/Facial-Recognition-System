import numpy as np
import onnxruntime as ort
class ONNXRuntime:
    def __init__(self, model_path, input_size):
        self.model_path = model_path
        self.input_size = input_size
        # Initialize the inference session
        self.session = self.load_session()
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
    def load_session(self):
        available = ort.get_available_providers()
        print(f"[INFO] Available providers: {available}")
        if "CUDAExecutionProvider" in available:
            try:
                print("[INFO] Attempting to initialize CUDA...")
                # Load NVIDIA runtime libraries
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
                session = self.create_session([
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider"
                ])
                if "CUDAExecutionProvider" in session.get_providers():
                    print("[INFO] CUDA initialized successfully.")
                    return session
                print("[WARNING] CUDA initialization failed.")
            except Exception as error:
                print(f"[WARNING] CUDA error: {error}")
        print("[INFO] Loading model on CPU...")
        return self.create_session([
            "CPUExecutionProvider"
        ])
    def inference(self, blob):
        try:
            return self.session.run(
                None,
                {self.session.get_inputs()[0].name: blob}
            )
        except Exception as error:
            if self.device != "CUDA":
                raise
            print(f"[WARNING] CUDA inference failed: {error}")
            print("[INFO] Switching to CPU...")
            self.session = self.create_session([
                "CPUExecutionProvider"
            ])
            return self.session.run(
                None,
                {self.session.get_inputs()[0].name: blob}
            )
    def warmup(self):
        width, height = self.input_size
        dummy_input = np.zeros(
            (1, 3, height, width),
            dtype=np.float32
        )
        self.inference(dummy_input)
