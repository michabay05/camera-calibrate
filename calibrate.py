import os
import math
import operator
from typing import Any, Callable

import cv2
import cv2_enumerate_cameras as cv2ec
from cv2_enumerate_cameras.camera_info import CameraInfo
from PIL import Image as PILImage
import numpy as np
from numpy.typing import NDArray

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Container, HorizontalGroup, VerticalGroup
from textual.validation import Number
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Input, Label, Select, Footer, Header, TabPane, TabbedContent, Static, Rule
from textual_image.widget import Image

import yaml

"""
TODO:
    [ ] Adjust order of tabs to be: [Masks, Focus]
        [ ] Set default active tab to 'Masks'
    [ ] Adjust export to match pre-defined schema
    [ ] Move servo config from focus to masks
        - to make camera focus ephemeral
    [ ] Add individual save button for
        - [ ] color threshold
        - [ ] servo config
    [ ] Set ctrl+s to 'save all' (instead of just 'save config')
    [x] Write up lab config values
    [ ] Add (add mask) button
"""

DEFAULT_SAVE_DIR = "."


class ScrollableInput(Input):
    def __init__(self, value: float = 0.0, range_min: float = 0.0, range_max: float = 1.0,
        placeholder="num", type="number", id=None, int_cast=False,
        on_change_callback: Callable[[float, float], None] | None = None, **kwargs):
        super().__init__(
            value= f"{value:.2f}" if not int_cast else f"{int(value)}",
            placeholder=placeholder,
            type=type,
            id=id,
            validators=[Number(minimum=range_min, maximum=range_max)],
            **kwargs
        )

        self.range_min = min(range_min, range_max)
        self.range_max = max(range_min, range_max)
        self.delta = 0.01 * (self.range_max - self.range_min)
        self.on_change_callback = on_change_callback
        self.int_cast = int_cast

    def on_mouse_scroll_up(self):
        new_val = min(self.range_max, float(self.value) + self.delta)
        if self.on_change_callback is not None:
            self.on_change_callback(new_val)
        self.value = f"{new_val:.2f}" if not self.int_cast else f"{int(new_val)}"

    def on_mouse_scroll_down(self):
        new_val = max(self.range_min, float(self.value) - self.delta)
        if self.on_change_callback is not None:
            self.on_change_callback(new_val)
        self.value = f"{new_val:.2f}" if not self.int_cast else f"{int(new_val)}"


class CameraFocus(Widget):
    SRC_SELECT_ID = "src-select"
    ADJUSTER_ID = "adjuster"
    SERVO1_ID = "servo1"
    SERVO2_ID = "servo2"

    threshold = reactive(0.21)
    servo1 = reactive(0.0)
    servo2 = reactive(0.0)
    HIGHLIGHT_COLOR = (0, 255, 0)
    ADJ_MOUSE_DELTA = 0.01

    PREVIEW_HEIGHT = 200
    PREVIEW_ASPECT_RATIO = 4/3
    DEFAULT_SAVE_FILE = "focus_config.yaml"

    DEFAULT_CSS = """
    #container {
        width: 50%;
        padding: 1;
        #main-frame {
            width: 100%;
            height: auto;
            margin: 0 0 1 0;
        }
        Select {
            width: 1fr;
        }
        Input { width: auto; }
        #servo-section {
            margin: 1 0;

            .servo-label {
                height: 100%;
                content-align-vertical: middle;
                width: auto;
                margin: 0 1;
            }

            .servo-input {
                width: 1fr;
            }
        }
    }
    """

    def __init__(self, update_cam: Callable[[int], None], **kwargs):
        super().__init__(**kwargs)
        self.update_cam = update_cam
        self.frame_img = Image(id="main-frame")
        self.config = {
            "camIndex": 0,
            "threshold": 0.15,
            "servo1": 0.0,
            "servo2": 0.0
        }

    @property
    def cfg_path(self):
        return f"{DEFAULT_SAVE_DIR}/{self.DEFAULT_SAVE_FILE}"

    def export_config(self, save_dir: str):
        # TODO(mabay): Add export of camera focus config
        os.makedirs(save_dir, exist_ok=True)
        with open(self.cfg_path, "w") as f:
            yaml.dump(self.config, f, indent=4)

        self.notify(f"Focus info saved to {self.cfg_path}", title="Focus Config")

    def compose(self) -> ComposeResult:
        available_cams = cv2ec.enumerate_cameras()
        cam_options = [(f"[{cam.index}] {cam.name}", cam.index)
            for cam in available_cams]
        cam_indices = [c[1] for c in cam_options]

        if os.path.exists(self.cfg_path):
            with open(self.cfg_path, "r") as f:
                self.config = yaml.load(f, Loader=yaml.Loader)

        self.cam_index = self.config.get("camIndex", 0)
        self.threshold = self.config.get("threshold", 0.1)
        self.servo1 = self.config.get("servo1", 0.0)
        self.servo2 = self.config.get("servo2", 0.0)

        if self.cam_index == 0:
            self.cam_index = cam_indices[0]
        elif self.cam_index not in cam_indices:
            raise ValueError(f"Unknown camera index selected: {self.cam_index}")

        self.update_cam(self.cam_index)

        yield Container(
            self.frame_img,
            HorizontalGroup(
                Select(
                    cam_options,
                    value=self.cam_index,
                    prompt="Camera Source",
                    id=self.SRC_SELECT_ID,
                ),
                ScrollableInput(
                    value=self.threshold,
                    placeholder="min",
                    id=self.ADJUSTER_ID,
                ),
            ),
            HorizontalGroup(
                HorizontalGroup(
                    Label("Servo 1", classes="servo-label"),
                    ScrollableInput(
                        value=self.servo1,
                        placeholder="servo1",
                        id=self.SERVO1_ID,
                        classes="servo-input"
                    )
                ),
                HorizontalGroup(
                    Label("Servo 2", classes="servo-label"),
                    ScrollableInput(
                        value=self.servo2,
                        placeholder="servo2",
                        id=self.SERVO2_ID,
                        classes="servo-input"
                    )
                ),
                id="servo-section"
            ),
            id="container"
        )

    def frame_update(self, frame):
        """ Apply focus peaking algorithm """
        # Downscale original frame
        fh, fw = frame.shape[:2]
        small_frame = cv2.resize(frame,
            (int(self.PREVIEW_ASPECT_RATIO*self.PREVIEW_HEIGHT), self.PREVIEW_HEIGHT),
            interpolation=cv2.INTER_NEAREST)

        # Grayscale
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

        # TODO(mabay): Not sure if blur is needed here
        # gauss_blur = ski.filters.gaussian(gray, sigma=0.4)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = cv2.magnitude(gx, gy)

        # Threshold
        mask = edges > (self.threshold * edges.max())

        # Apply to highlight to edges on the small frame
        hr, hg, hb = self.HIGHLIGHT_COLOR
        small_frame[mask, 0] = hr
        small_frame[mask, 1] = hg
        small_frame[mask, 2] = hb

        # Upscale frame back to the original size
        resized_out = cv2.resize(small_frame, (int(self.PREVIEW_ASPECT_RATIO*fh), fh),
            interpolation=cv2.INTER_NEAREST)
        self.frame_img.image = PILImage.fromarray(
            cv2.cvtColor(resized_out, cv2.COLOR_BGR2RGB))

    @on(Select.Changed)
    def select_changed(self, event: Select.Changed) -> None:
        select = event.select
        if select.id == self.SRC_SELECT_ID:
            self.cam_index = int(select.value) if select.value else 0
            self.update_cam(self.cam_index)

    @on(Input.Changed)
    def input_changed(self, event: Input.Changed) -> None:
        input_val = float(event.input.value)
        match event.input.id:
            case self.ADJUSTER_ID: self.threshold = input_val
            case self.SERVO1_ID  : self.servo1 = input_val
            case self.SERVO2_ID  : self.servo2 = input_val

    def watch_threshold(self, new_threshold) -> None:
        if not self.is_mounted:
            return
        self.query_one(f"#{self.ADJUSTER_ID}").value = f"{new_threshold:.2f}"
        self.config["threshold"] = new_threshold

    def watch_servo1(self, new_servo1) -> None:
        if not self.is_mounted:
            return
        self.query_one(f"#{self.SERVO1_ID}").value = f"{new_servo1:.2f}"
        self.config["servo1"] = new_servo1

    def watch_servo2(self, new_servo2) -> None:
        if not self.is_mounted:
            return
        self.query_one(f"#{self.SERVO2_ID}").value = f"{new_servo2:.2f}"
        self.config["servo2"] = new_servo2


Pair = tuple[int, int]
Triple = tuple[int, int, int]
def make_range(l: Pair, a: Pair, b: Pair) -> dict[str, Triple]:
    return {
        "min": (l[0], a[0], b[0]),
        "max": (l[1], a[1], b[1]),
    }

class MaskConfig(Widget):
    DEFAULT_CSS = """
    MaskConfig {
        height: auto;
        .range_group {
            Static {
                content-align: center middle;
                width: 0.3fr;
                height: 100%;
                margin: 0 1;
            }
            .in_range {
                min-width: 5vw;
                width: 1fr;
            }
        }
    }
    """

    values: reactive[list[int]] = reactive([0]*6)

    def __init__(self, initial_values: list[Pair], **kwargs) -> None:
        super().__init__(**kwargs)
        assert len(initial_values) == 3
        self.values = [el for p in initial_values for el in p]
        assert len(self.values) == 6

    def change_callback(self, new_val, index):
        self.values[index] = new_val

    def values_in_minmax_triples(self):
        mins, maxs = [], []
        for i, v in enumerate(self.values):
            if i % 2 == 0:
                mins.append(int(v))
            else:
                maxs.append(int(v))
        return tuple([mins, maxs])

    def compose(self):
        # TODO(mabay): Implement an Input validator that ensures $min < max$

        def make_input(index) -> ScrollableInput:
            return ScrollableInput(value=self.values[index], classes="in_range",
                range_min=0, range_max=255, int_cast=True,
                on_change_callback=lambda new_val: self.change_callback(new_val, index))

        self.scrollable_inputs = [make_input(i) for i in range(6)]
        yield VerticalGroup(
            HorizontalGroup(
                Static("L"),
                self.scrollable_inputs[0],
                self.scrollable_inputs[1],
                classes="range_group"
            ),
            HorizontalGroup(
                Label("A"),
                self.scrollable_inputs[2],
                self.scrollable_inputs[3],
                classes="range_group"
            ),
            HorizontalGroup(
                Label("B"),
                self.scrollable_inputs[4],
                self.scrollable_inputs[5],
                classes="range_group"
            ),
        )


class CameraMask(Widget):
    PREVIEW_HEIGHT = 150
    PREVIEW_ASPECT_RATIO = 4/3
    DEFAULT_SAVE_FILE = "mask_config.yaml"

    DEFAULT_CSS = """
    #container {
        width: 50%;
        align: center middle;
        height: auto;
        padding: 1;
        #orig-frame, #masked-frame {
            width: 1fr;
            height: auto;
            margin: 1;
        }
        #mask_settings {
            height: auto;
            Select {
                width: 1fr;
            }
            MaskConfig { width: 1fr; }
        }
        #servo-section {
            margin: 1 0;

            .servo-label {
                height: 100%;
                content-align-vertical: middle;
                width: auto;
                margin: 0 1;
            }

            .servo-input {
                width: 1fr;
            }
        }
    }
    """

    servo1: reactive[int] = reactive(0.1)
    servo2: reactive[int] = reactive(0.1)

    def __init__(self, update_cam: Callable[[int], None], **kwargs):
        super().__init__(**kwargs)
        self.update_cam = update_cam
        self.orig_img = Image(id="orig-frame")
        self.masked_img = Image(id="masked-frame")
        self.lab_data = {
            "red":   make_range((0, 255), (  0, 127), (  0, 255)),
            "green": make_range((0, 255), (  0, 255), (125, 255)),
        }
        self.count = 0

    def compose(self):
        mask_options = [(m, i) for (i, m) in enumerate(self.lab_data.keys())]
        self.mask_config = MaskConfig([(0, 255), (0, 127), (0, 255)])
        self.mask_select = Select(mask_options, allow_blank=False)
        yield Container(
            HorizontalGroup(
                self.orig_img,
                self.masked_img,
            ),
            HorizontalGroup(
                self.mask_select,
                self.mask_config,
                id="mask_settings"
            ),
            Rule(line_style="dashed"),
            HorizontalGroup(
                HorizontalGroup(
                    Label("Servo 1", classes="servo-label"),
                    ScrollableInput(
                        value=self.servo1,
                        placeholder="servo1",
                        classes="servo-input"
                    )
                ),
                HorizontalGroup(
                    Label("Servo 2", classes="servo-label"),
                    ScrollableInput(
                        value=self.servo2,
                        placeholder="servo2",
                        classes="servo-input"
                    )
                ),
                id="servo-section"
            ),
            id="container"
        )

    @property
    def cfg_path(self):
        return f"{DEFAULT_SAVE_DIR}/{self.DEFAULT_SAVE_FILE}"

    def export_config(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        with open(self.cfg_path, "w") as f:
            yaml.dump(self.lab_data, f, indent=4)

        self.notify(f"Masking info saved to {self.cfg_path}", title="Mask config")

    def frame_update(self, frame):
        # Update lab_data
        target_color = self.mask_select.name
        self.lab_data[target_color] = threshold = self.mask_config.values_in_minmax_triples()
        
        fh, _ = frame.shape[:2]
        preview_size = (int(self.PREVIEW_ASPECT_RATIO*fh), fh)
        resized_frame = cv2.resize(frame, preview_size, interpolation=cv2.INTER_NEAREST)
        resized_clean = resized_frame.copy()

        resized_clean = cv2.GaussianBlur(resized_clean, (3, 3), 3)

        # Convert to LAB space
        resized_clean = cv2.cvtColor(resized_clean, cv2.COLOR_BGR2LAB)

        # run "black-white" detection
        detection_image = cv2.inRange(resized_clean, *[tuple(li) for li in threshold])
        self.orig_img.image = PILImage.fromarray(
            cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB))
        self.masked_img.image = PILImage.fromarray(
            cv2.cvtColor(detection_image, cv2.COLOR_GRAY2BGR))


class Calibration(App):
    DEFAULT_CSS = """
    TabbedContent { height: 1fr; }
    TabPane { height: 1fr; }
    CameraFocus, CameraMask { width: 1fr; height: 1fr; }
    """

    BINDINGS = [
        ("ctrl+s", "save_config", "Save config"),
    ]

    def action_save_config(self):
        self.camera_focus.export_config(DEFAULT_SAVE_DIR)
        self.camera_mask.export_config(DEFAULT_SAVE_DIR)

    def on_mount(self):
        # self.tc.active = "mask-tab"
        self.set_interval(1/30, self.tick)

    def on_unmount(self):
        self.cam.release()

    def tick(self):
        ret, frame = self.cam.read()
        if not ret:
            return

        # TODO(mabay): Find a better way to ensure that only one of these updates
        # function is triggered.
        match self.tc.active:
            case "mask-tab" : self.camera_mask.frame_update(frame)
            case "focus-tab": self.camera_focus.frame_update(frame)

    def update_camera(self, cam_index: int) -> None:
        self.cam.release()
        self.cam = cv2.VideoCapture(cam_index)

    def compose(self) -> ComposeResult:
        self.cam = cv2.VideoCapture(0)
        self.camera_focus = CameraFocus(self.update_camera)
        self.camera_mask = CameraMask(self.update_camera)

        yield Header()
        self.tc = TabbedContent(id="tabs-container")
        with self.tc:
            with TabPane("Masks", id="mask-tab"):
                yield self.camera_mask
            with TabPane("Focus", id="focus-tab"):
                yield self.camera_focus

        yield Footer()


if __name__ == "__main__":
    Calibration().run()