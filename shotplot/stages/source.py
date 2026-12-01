"""Image sources."""
import cv2 as cv
import numpy as np

from shotplot.parameters import Parameter, ParameterSet
from shotplot.stages.base import ImageSource


class FileImageSource(ImageSource):
    def __init__(self, path: str = ""):
        super().__init__()
        self.params = ParameterSet("FileImageSource", [
            Parameter("path", "Image path", path, kind="str")])

    def process(self, ctx):
        path = self.params["path"].value
        try:
            data = np.fromfile(path, np.uint8)
        except OSError:
            raise FileNotFoundError(path) from None
        image = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
        if image is None:
            raise FileNotFoundError(path)
        ctx.set("image", image, "FileImageSource")
