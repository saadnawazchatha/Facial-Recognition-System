from .config import (
    INPUT_SIZE,
    CONFIDENCE_THRESHOLD,
    NMS_THRESHOLD
)
from .model import download_model
from .runtime import ONNXRuntime
from .preprocessing import preprocess
from .postprocessing import postprocess
class SCRFDDetector:
    def __init__(
        self,
        input_size=INPUT_SIZE,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        nms_threshold=NMS_THRESHOLD,
        *,
        use_cuda=True,
    ):
        self.input_size = tuple(input_size)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        if (
            len(self.input_size) != 2
            or any(size <= 0 or size % 32 for size in self.input_size)
        ):
            raise ValueError(
                "Input width and height must be positive multiples of 32."
            )
        # Check and download the SCRFD model
        self.model_path = download_model()
        # Initialize the inference runtime
        self.runtime = ONNXRuntime(
            self.model_path,
            self.input_size,
            use_cuda=use_cuda,
        )
        # Validate SCRFD model output structure
        if len(self.runtime.session.get_outputs()) not in (6, 9):
            raise ValueError("Unsupported SCRFD model outputs.")
        print("[INFO] SCRFD initialized successfully.")
    @property
    def device(self):
        return self.runtime.device
    def detect(self, image):
        """
        Detect faces in a BGR image.
        Returns:
            Array containing [x1, y1, x2, y2, confidence].
        """
        if image is None or image.size == 0:
            raise ValueError("Invalid input image.")
        # Step 1: Prepare the input image
        blob, scale_x, scale_y = preprocess(
            image,
            self.input_size
        )
        # Step 2: Run SCRFD inference
        outputs = self.runtime.inference(blob)
        # Step 3: Process model predictions
        detections = postprocess(
            outputs=outputs,
            input_size=self.input_size,
            image_shape=image.shape,
            scale_x=scale_x,
            scale_y=scale_y,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold
        )
        return detections
