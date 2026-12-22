# Copyright (c) 2025 Valentin Boussot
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
#
# SPDX-License-Identifier: Apache-2.0

"""Interactive segmentation with a prompted app: clicks and boxes placed in the views, a prediction after each.

A prompted app declares a ``FIDUCIALS`` input (the prompts: points labelled ``positive``, ``negative`` or ``box``, in
the order they were given) and an optional ``SEGMENTATION`` one (the last mask). Each placed, moved or deleted point
runs the app again on the image, every prompt so far and the object's current segment, which may have been edited by
hand in between; the result replaces that segment. The app runs in a session that keeps its model loaded
(``konfai-apps infer <app> --session``), in Slicer's Python or on the selected konfai-apps server, so a correction
costs a prediction, not a model load. The session is asked for boxes (``"incremental": true``): a prediction then
says where its mask moved, and only those boxes are pasted into the segment.
"""

import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813
import sitkUtils
import slicer
import vtk
from qt import QHBoxLayout, QLabel, QProcess, QProcessEnvironment, QPushButton, QVBoxLayout, QWidget

PREFIX = "konfai-session:"
# kind: (button, colour); the labels are the ones a prompted app reads (konfai.network.prompted)
KINDS = {
    "positive": ("+ Point", (0.18, 0.75, 0.25)),
    "negative": ("− Point", (0.9, 0.2, 0.2)),
    "box": ("Box (2 corners)", (1.0, 0.75, 0.0)),
}


def prompted_inputs(app) -> tuple[str, str | None] | None:
    """The keys of a prompted app's prompts input and last-mask input (None if it takes none), or None for an app
    that takes no prompts."""
    types = {
        key: str(getattr(entry.volume_type, "value", entry.volume_type)) for key, entry in app.get_inputs().items()
    }
    prompts = next((key for key, kind in types.items() if kind == "FIDUCIALS"), None)
    if prompts is None:
        return None
    return prompts, next((key for key, kind in types.items() if kind == "SEGMENTATION"), None)


def grid_in_segmentation(volume_node, segmentation) -> vtk.vtkMatrix4x4:
    """The volume's IJK to RAS matrix in the segmentation's own coordinates, both parent transforms taken in; refused
    where these are a non-linear transform apart."""
    between, grid = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
    if not slicer.vtkMRMLTransformNode.GetMatrixTransformBetweenNodes(
        volume_node.GetParentTransformNode(), segmentation.GetParentTransformNode(), between
    ):
        raise ValueError("the image and the segmentation are a non-linear transform apart: harden it")
    volume_node.GetIJKToRASMatrix(grid)
    vtk.vtkMatrix4x4.Multiply4x4(between, grid, grid)
    return grid


@contextmanager
def segment_reference(volume_node, segmentation):
    """The reference a segment is read and written on, voxel for voxel with the volume: a labelmap on the volume's
    grid in the segmentation's own coordinates, under its parent transform. With the volume itself, Slicer (5.12)
    writes the segment a voxel or more off when the two are under different transforms: its labelmap import applies
    the transform between them twice. Between this reference and the segmentation there is none."""
    reference = slicer.modules.volumes.logic().CreateAndAddLabelVolume(volume_node, "__grid__")
    try:
        reference.SetIJKToRASMatrix(grid_in_segmentation(volume_node, segmentation))
        reference.SetAndObserveTransformNodeID(segmentation.GetTransformNodeID())
        yield reference
    finally:
        slicer.mrmlScene.RemoveNode(reference)


def paste(volume_node, segmentation, segment: str, box: tuple, values: np.ndarray):
    """``values`` (a mask, z y x) in place of ``box`` (slices z y x of the volume's grid) in the segment: in its
    labelmap itself when that lies on the volume's grid, holds the box and is the segment's alone (the labelmap and
    the segment returned, to signal once every box is in); else the segment read whole, the box put in, written back
    (None)."""
    held = segmentation.GetSegmentation()
    name = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
    alone = len(held.GetSegmentIDsForLayer(held.GetLayerIndex(segment))) == 1
    if held.GetSourceRepresentationName() == name and alone:
        labelmap = held.GetSegment(segment).GetRepresentation(name)
        grid, own = grid_in_segmentation(volume_node, segmentation), vtk.vtkMatrix4x4()
        labelmap.GetImageToWorldMatrix(own)
        if all(abs(own.GetElement(i, j) - grid.GetElement(i, j)) < 1e-6 for i in range(3) for j in range(4)):
            extent = labelmap.GetExtent()  # x y z, inclusive
            starts = [extent[4 - 2 * axis] for axis in range(3)]
            if all(
                starts[axis] <= side.start and side.stop - 1 <= extent[5 - 2 * axis] for axis, side in enumerate(box)
            ):
                array = slicer.util.arrayFromSegmentInternalBinaryLabelmap(segmentation, segment)
                at = tuple(slice(side.start - start, side.stop - start) for side, start in zip(box, starts))
                array[at] = values * held.GetSegment(segment).GetLabelValue()
                return labelmap, held.GetSegment(segment)
    with segment_reference(volume_node, segmentation) as reference:
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment, reference)
        mask[box] = values
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, segmentation, segment, reference)
    return None


class InteractiveSegmentation(QWidget):
    def __init__(self, panel) -> None:
        super().__init__()
        self.panel = panel
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.buttons = {}
        for kind, (text, _) in KINDS.items():
            button = QPushButton(text)
            button.checkable = True
            button.toolTip = f"Place {kind} prompts in the views (click again to stop)"
            button.toggled.connect(lambda checked, k=kind: self._on_kind(k, checked))
            row.addWidget(button)
            self.buttons[kind] = button
        self.layout().addLayout(row)
        row = QHBoxLayout()
        new_object = QPushButton("Keep and new object")
        new_object.toolTip = "Keep this object's segment and start the next one"
        new_object.clicked.connect(self.new_object)
        reset = QPushButton("Reset")
        reset.toolTip = "Delete this object's prompts and empty its segment"
        reset.clicked.connect(self.reset)
        row.addWidget(new_object)
        row.addWidget(reset)
        self.layout().addLayout(row)
        self.status = QLabel("Select an image, then place a positive point or draw a box.")
        self.status.setWordWrap(True)
        self.layout().addWidget(self.status)

        self.process = QProcess()
        self.process.readyReadStandardOutput.connect(self._on_output)
        self.process.readyReadStandardError.connect(self._on_worker_stderr)
        self.process.errorOccurred.connect(self._on_worker_error)
        self.process.finished.connect(self._on_worker_finished)
        self._worker_key = None  # (app, devices) the running worker serves
        self._ready = False
        self._pending = False  # prompts changed while a prediction ran
        self._inflight = None  # the id of the Object event whose Prediction is awaited
        self._asked = None  # the id of the one whose Prediction is still wanted (None: prompts reset since)
        self._image = None  # the id of the session's image
        self._image_event = None  # the id of the Image event that adds it
        self._objects: dict[tuple, str] = {}  # each segment's object in the session, by segmentation ID and segment
        self._added: tuple | None = None  # the segment whose object the event in flight adds
        self._app = None
        self._keys: tuple[str, str | None] | None = None
        self._dir = Path(tempfile.mkdtemp(prefix="konfai-interactive-"))
        self._nodes: dict[str, object] = {}
        self._observers: list[tuple[object, int]] = []
        self._order: list[tuple[str, str]] = []  # (kind, control point ID), in the order they were given
        self._volume = None  # (node ID, image MTime) of the exported volume, and its SimpleITK header
        self._header: sitk.Image = None
        self._opening = None  # the id of the Session event that asks the worker for boxes
        self._revision = 0  # the session's revision the segments hold
        self._said: list[dict] = []  # the events of the revision being said
        self._where: dict[str, tuple] = {}  # each object's volume, segmentation and segment
        self._grids: dict[str, bool] = {}  # whether each output is shown: its object's first, on the image's grid
        self._shown: dict[str, str] = {}  # each object's output shown, by its group
        self._said_hash: dict[str, str] = {}  # each object's shown output, as the session last said it: its hash
        self._segment = None  # the current object's segment ID
        self._sent = None  # what the last request was made of: one click fires several events
        self._target: tuple = ()  # the segmentation ID and segment the request in progress answers into

    # ---- app and worker ---------------------------------------------------------------------------------------

    def set_app(self, app) -> bool:
        """Follow the selected app: shown, and its worker started at the first prompt, only for a prompted one."""
        keys = prompted_inputs(app) if app is not None else None
        if app is not self._app:
            self._stop_worker()
            self._app, self._keys = app, keys
        self.setVisible(keys is not None)
        if keys is None:
            self._place(None)
        return keys is not None

    def _start_worker(self) -> None:
        devices = self.panel.template.get_device()
        server, _ = self.panel.template.get_remote_server()
        settings = self.panel._param_override_set_args() if server is None else []  # a server's runs the app as it is
        key = (self._app.get_name(), tuple(devices), str(server), tuple(settings))  # a change starts another worker
        if self._worker_key == key and self.process.state() != QProcess.NotRunning:
            return
        self._stop_worker()
        self._worker_key, self._ready = key, False
        self._image, self._objects, self._volume = None, {}, None  # a new session holds nothing yet
        self._opening, self._where = None, {}
        # The app's own inference, kept loaded (konfai-apps infer --session), tuned as the inference panel tunes it;
        # its outputs and its journal (konfai-session.jsonl) in session/.
        args = ["-u", "-m", "konfai_apps", "infer", self._app.get_name(), "--session", "-o", str(self._dir / "session")]
        args += ["--gpu", *devices] if devices else ["--cpu", "1"]
        args += settings
        environment = QProcessEnvironment.systemEnvironment()
        if server is not None:
            options = server.cli_args()
            if server.token:  # by the environment: a command line is readable by every user of the machine
                environment.insert("KONFAI_API_TOKEN", server.token)
                del options[options.index("--token") : options.index("--token") + 2]
            args += options
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(self._dir))
        where = f" on {server.name}" if server is not None else ""
        self.status.setText(f"Starting {self._app.get_display_name()}{where}…")
        self.process.start(sys.executable, args)

    def _stop_worker(self) -> None:
        self._worker_key = None  # a stop of ours, not a crash
        if self.process.state() != QProcess.NotRunning:
            # Its input closed, the worker ends: a server's session is closed with it, its model's memory freed.
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(5000):
                self.process.kill()
                self.process.waitForFinished(2000)
        self._ready, self._inflight, self._pending = False, None, False

    def _on_worker_error(self, error) -> None:
        if error == QProcess.FailedToStart and self._worker_key is not None:
            self._worker_key = None
            self._show_error(f"Could not start the segmentation worker. {self.process.errorString()}")

    def _on_worker_stderr(self) -> None:
        message = self.process.readAllStandardError().data().decode(errors="replace").strip()
        if message:
            self.panel._update_logs(message, False)

    def _show_error(self, message: str) -> None:
        self.status.setText(message)
        self.panel._update_logs(message, False)

    def _on_worker_finished(self, *_) -> None:
        if self._worker_key is not None:  # not stopped by us
            self._show_error("The segmentation worker stopped. See the module log and place a point to retry.")
        self._worker_key, self._ready, self._inflight, self._sent = None, False, None, None

    def _on_output(self) -> None:
        while self.process.canReadLine():
            line = self.process.readLine().data().decode(errors="replace").rstrip()
            if not line.startswith(PREFIX):
                if line:
                    self.panel._update_logs(line, False)
                continue
            message = json.loads(line[len(PREFIX) :])
            if message.get("type") == "Session" or (self._opening and message.get("refused") == self._opening):
                if self._opening is None:  # the worker's own Session: boxes asked for, once
                    self._opening = self._send("Session", "add", "/session", {"incremental": True})["id"]
                elif "refused" in message:  # the session did not open: the next prompt starts another worker
                    self._stop_worker()
                    self._show_error(f"The segmentation session did not start. {message['reason']}")
                else:
                    self._ready, self._revision, self._said, self._grids, self._shown = True, 0, [], {}, {}
                    self._run()
                continue
            shown = self._revise(message)
            cause = message.get("refused") if "refused" in message else message.get("data", {}).get("cause")
            if "refused" in message and cause == self._image_event:  # the image not taken: sent at the next prompt
                self._volume = self._image = None
                self._show_error(f"The image could not be sent to the segmentation session. {message['reason']}")
            answer = message.get("type") == "Prediction" or "refused" in message
            if not answer or cause != self._inflight:
                continue  # an event the session took, or an answer to an Image event
            self._inflight = None
            if "refused" in message and self._added is not None:  # an object the session did not take: added again
                self._objects.pop(self._added, None)
            failed = "refused" not in message and "error" in message["data"]
            if cause != self._asked:
                pass  # an answer for prompts reset since: nothing to show
            elif "refused" in message:
                self._sent = None  # the same prompts may be tried again
                self._show_error(f"Segmentation failed. {message['reason']}")
            elif failed:
                self._sent = None
                self._show_error(f"Segmentation failed. {message['data']['error']}")
            else:  # its boxes pasted already, or why not said
                self._remember(message["data"].get("outputs", {}))
                if shown:
                    self.status.setText(
                        f"Segmented in {message['data']['seconds']:.1f} s ({len(self._order)} prompts)."
                    )
            if self._pending:
                self._pending = False
                self._run()

    def _revise(self, message: dict) -> bool:
        """An incremental session's events: those of its outputs kept until the event that ends their revision (a
        Prediction, the answer to a removal, a Resync); then, from the revision the segments hold, each box of an
        object's shown output pasted into its segment, each labelmap signalled once. A failed prediction pastes
        nothing; a revision missed, said in part or not pasted whole asks for a Resync at the next. An object whose
        segment was deleted is removed, as a reset removes it: a segment restored then is a new object's. Whether every
        box of a shown output went in (none off the image's grid, none of a segment deleted since)."""
        data = message.get("data", {})
        if message.get("type") in ("PredictionStarted", "OutputDescription", "OutputUpdate", "OutputRemoved"):
            self._said.append(message)
            return True
        if "refused" in message or "revision" not in data:
            return True
        said, self._said = self._said, []
        if data.get("base", data.get("since")) != self._revision or "error" in data:  # missed, failed or said in part
            for entry in said:  # none pasted
                if entry["type"] == "OutputUpdate":
                    (self._dir / "session" / entry["data"]["path"]).unlink(missing_ok=True)
            if data["revision"] == self._revision:
                return True
            if message["type"] == "Resync" and "error" in data:  # not asked again before the next prediction
                self._show_error(f"Could not display the segmentation. {data['error']}")
                return False
            self._send("Resync", "add", "/session", {"since": self._revision})
            return False
        touched, shown, revision = set(), True, data["revision"]
        for entry in said:
            _, _, image, _, name, _, group = entry["path"].split("/")[:7] if "/outputs/" in entry["path"] else [""] * 7
            if entry["type"] == "OutputDescription":
                first = self._shown.setdefault(name, group) == group
                self._grids[entry["path"]] = first and self._on_grid(entry["data"])
            if entry["type"] != "OutputUpdate":
                continue
            file = self._dir / "session" / entry["data"]["path"]
            if image != self._image or self._shown.get(name) != group:
                file.unlink(missing_ok=True)  # not shown
                continue
            volume_node, segmentation, segment = self._where.get(name, (None, None, ""))
            there = all(
                node is not None and slicer.mrmlScene.IsNodePresent(node) for node in (volume_node, segmentation)
            )
            if not there or not segmentation.GetSegmentation().GetSegment(segment):
                shown = False
                self._drop(name)  # its segment gone: the object goes, as a reset lets it go
            elif not self._grids.get(entry["path"]):
                shown = False
            else:
                try:
                    values = sitk.GetArrayFromImage(sitk.ReadImage(str(file))) > 0
                    box = tuple(slice(*side) for side in reversed(entry["data"]["box"]))
                    touched.add(paste(volume_node, segmentation, segment, box, values))
                except Exception as error:  # not pasted: the segments stay at their revision, resynced at the next
                    shown, revision = False, self._revision
                    self._show_error(f"Could not display the segmentation. {error}")
            file.unlink(missing_ok=True)  # pasted: the journal keeps its hash
        self._revision = revision
        for labelmap, pasted in touched - {None}:  # the image, then its segment: the views redraw
            labelmap.Modified()
            pasted.Modified()
        return shown

    def _on_grid(self, described: dict) -> bool:
        """Whether an output lies on the image's grid, said if not: a box is pasted on the image's voxels."""
        header = self._header
        same = (
            list(described["size"]) == list(header.GetSize())
            and np.allclose(described["spacing"], header.GetSpacing(), rtol=0, atol=1e-6)
            and np.allclose(described["origin"], header.GetOrigin(), rtol=0, atol=1e-4)
            and np.allclose(np.ravel(described["direction"]), header.GetDirection(), rtol=0, atol=1e-6)
        )
        if not same:
            self._show_error("The segmentation is not on the image's grid: it cannot be shown.")
        return same

    def _send(self, type_: str, kind: str, path: str, data: dict) -> dict:
        """A new event of Slicer's (:func:`konfai_apps.interactive.event`), written to the worker: the event."""
        from konfai_apps.interactive import event

        sent = event(type_, kind, path, data, source="slicer")
        if self.process.write((json.dumps(sent) + "\n").encode()) < 0:
            raise RuntimeError("Could not send the prompts to the segmentation worker.")
        return sent

    # ---- prompts ----------------------------------------------------------------------------------------------

    def _node(self, kind: str):
        node = self._nodes.get(kind)
        if node is None or slicer.mrmlScene.GetNodeByID(node.GetID()) is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", f"KonfAI {kind}")
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetSelectedColor(*KINDS[kind][1])
            node.GetDisplayNode().SetColor(*KINDS[kind][1])
            node.GetDisplayNode().SetPointLabelsVisibility(False)  # the colour tells the kind
            node.SetAttribute("KonfAI.kind", kind)
            for event, callback in (
                (slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._on_point_added),
                (slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent, lambda *_: self.changed()),
                (slicer.vtkMRMLMarkupsNode.PointRemovedEvent, lambda *_: self.changed()),
            ):
                self._observers.append((node, node.AddObserver(event, callback)))
            self._nodes[kind] = node
        return node

    def _uncheck(self, keep: str | None = None) -> None:
        for kind, button in self.buttons.items():
            if kind != keep:
                button.blockSignals(True)
                button.checked = False
                button.blockSignals(False)

    def _on_kind(self, kind: str, checked: bool) -> None:
        if checked:
            self._uncheck(keep=kind)
        self._place(kind if checked else None)

    def _place(self, kind: str | None) -> None:
        """Put the views in persistent place mode on ``kind``'s points, or back in view mode."""
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        if kind is None:
            self._uncheck()
            interaction.SetCurrentInteractionMode(interaction.ViewTransform)
            return
        node = self._node(kind)
        slicer.app.applicationLogic().GetSelectionNode().SetReferenceActivePlaceNodeClassName(node.GetClassName())
        slicer.app.applicationLogic().GetSelectionNode().SetActivePlaceNodeID(node.GetID())
        interaction.SetPlaceModePersistence(1)
        interaction.SetCurrentInteractionMode(interaction.Place)

    def _on_point_added(self, node, _event) -> None:
        self._order.append(
            (node.GetAttribute("KonfAI.kind"), node.GetNthControlPointID(node.GetNumberOfControlPoints() - 1))
        )
        self.changed()

    def _prompts(self) -> tuple[np.ndarray, list[str]]:
        """Every prompt still in the scene, in LPS, with its kind, in the order given; a point deleted drops out."""
        points, kinds, kept = [], [], []
        for kind, point_id in self._order:
            node = self._nodes.get(kind)
            index = node.GetNthControlPointIndexByID(point_id) if node is not None else -1
            if index < 0:
                continue
            ras = node.GetNthControlPointPositionWorld(index)
            points.append([-ras[0], -ras[1], ras[2]])
            kinds.append(kind)
            kept.append((kind, point_id))
        self._order = kept
        return np.array(points, dtype=float).reshape(-1, 3), kinds

    # ---- runs -------------------------------------------------------------------------------------------------

    def changed(self) -> None:
        """The prompts changed: run again, now or once the run in progress answers."""
        if self._keys is None:
            return
        if self._inflight is not None:
            self._pending = True
            return
        self._run()

    def _run(self) -> None:
        try:
            self._send_prediction()
        except Exception as error:
            self._inflight, self._sent = None, None
            self._show_error(f"Could not prepare the prediction. {error}")

    def _send_prediction(self) -> None:
        points, kinds = self._prompts()
        if not len(points):
            return
        if kinds.count("box") % 2:
            self.status.setText("Place the second corner of the box.")
            return
        volume_node = self.panel.ui.inputVolumeSelector.currentNode()
        if volume_node is None:
            self.status.setText("Select the image to segment.")
            return
        self._start_worker()
        if not self._ready:
            return  # sent once the worker says it is ready
        from konfai_apps.interactive import uuid7

        state = (volume_node.GetID(), volume_node.GetImageData().GetMTime())
        sent = (points.tobytes(), tuple(kinds), state)
        if sent == self._sent:
            return
        if self._volume != state:
            self.status.setText("Preparing the image for segmentation…")
            self.status.repaint()
            image = sitkUtils.PullVolumeFromSlicer(volume_node)
            sitk.WriteImage(image, str(self._dir / "Volume.mha"))
            self._volume, self._header = state, image
            if self._image is not None:  # the last image, and its objects, let go
                self._send("Image", "remove", f"/images/{self._image}", {})
            self._image, self._objects, self._where = uuid7(), {}, {}
            uri = str(self._dir / "Volume.mha")
            self._image_event = self._send("Image", "add", f"/images/{self._image}", {"uri": uri})["id"]
        _, previous_key = self._keys
        inputs = [{"image": self._image}, {"points": points.tolist(), "kinds": list(kinds)}]
        segmentation, segment = self._current_segment(volume_node)
        key = (segmentation.GetID(), segment)  # a segment ID repeats across segmentations
        known = self._objects.get(key)
        if known is not None and self._where[known][1] is not segmentation:  # its node gone, the ID taken again
            self._drop(known)
            known = None
        if previous_key is not None:
            with segment_reference(volume_node, segmentation) as reference:
                mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment, reference)
            mask = None if mask is None else (mask > 0).astype(np.uint8)
            said = self._said_hash.get(known) if known is not None else None
            # The segment handed only where it is not what the session last said of it (edited by hand, or drawn
            # before the first prompt): the session goes on from its own mask otherwise.
            if mask is not None and (mask.any() if said is None else self._hash(mask) != said):
                previous = sitk.GetImageFromArray(mask)
                previous.CopyInformation(self._header)
                sitk.WriteImage(previous, str(self._dir / f"{previous_key}.mha"))
                inputs.append({"file": str(self._dir / f"{previous_key}.mha")})
                if known is not None:  # the session's boxes would count from its own mask: a new object, said whole
                    self._drop(known)
                    known = None
        self._objects[key] = known or uuid7()
        self._where[self._objects[key]] = (volume_node, segmentation, segment)
        path = f"/images/{self._image}/objects/{self._objects[key]}"
        asked = self._send("Object", "update" if known else "add", path, {"inputs": inputs})
        self._sent, self._target = sent, key
        self._inflight = self._asked = asked["id"]
        self._added = None if known else key
        self.status.setText("Segmenting…")

    def _drop(self, name: str) -> None:
        """Object ``name`` let go, with the session's outputs and states of it."""
        if self._where.pop(name, None) is not None:
            self._objects = {held: known for held, known in self._objects.items() if known != name}
            self._said_hash.pop(name, None)
            self._send("Object", "remove", f"/images/{self._image}/objects/{name}", {})

    def _remember(self, outputs: dict) -> None:
        """The hash the session says of the requested object's output: its segment hashes the same until edited."""
        known = self._objects.get(self._target)
        if known is None:
            return
        group = self._shown.get(known)
        if isinstance(outputs.get(group), dict) and "hash" in outputs[group]:
            self._said_hash[known] = outputs[group]["hash"]

    def _hash(self, mask: np.ndarray) -> str:
        """A mask on the image's grid hashed as the session hashes its output, by tiles."""
        from konfai_apps.interactive import tiled_hash

        geometry = {key: np.asarray(getattr(self._header, f"Get{key}")()) for key in ("Origin", "Spacing", "Direction")}
        return tiled_hash(mask[None], geometry)

    def _current_segment(self, volume_node):
        """The output segmentation and the current object's segment in it, made if missing."""
        segmentation = self.panel.ui.outputVolumeSelector.currentNode()
        if segmentation is None or not segmentation.IsA("vtkMRMLSegmentationNode"):
            segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{self._app.get_name()}")
            segmentation.CreateDefaultDisplayNodes()
            segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume_node)
            self.panel.ui.outputVolumeSelector.setCurrentNode(segmentation)
        if self._segment is None or segmentation.GetSegmentation().GetSegment(self._segment) is None:
            count = segmentation.GetSegmentation().GetNumberOfSegments()
            self._segment = segmentation.GetSegmentation().AddEmptySegment("", f"Object {count + 1}")
        return segmentation, self._segment

    # ---- objects ----------------------------------------------------------------------------------------------

    def _clear_prompts(self) -> None:
        for node in self._nodes.values():
            if slicer.mrmlScene.GetNodeByID(node.GetID()) is not None:
                node.RemoveAllControlPoints()
        self._order = []
        self._pending, self._sent = False, None
        self._asked = None  # the answer of a prediction in progress is for prompts that are gone

    def reset(self) -> None:
        self._clear_prompts()
        segmentation = self.panel.ui.outputVolumeSelector.currentNode()
        known = self._objects.pop((segmentation.GetID(), self._segment), None) if segmentation is not None else None
        if known is not None and self._ready:  # its history let go too: the next point starts it again
            del self._where[known]  # a prediction of it still running not pasted
            self._send("Object", "remove", f"/images/{self._image}/objects/{known}", {})
        if self._segment is not None and segmentation is not None and segmentation.IsA("vtkMRMLSegmentationNode"):
            volume_node = self.panel.ui.inputVolumeSelector.currentNode()
            if volume_node is not None and segmentation.GetSegmentation().GetSegment(self._segment) is not None:
                empty = np.zeros(slicer.util.arrayFromVolume(volume_node).shape, np.uint8)
                with segment_reference(volume_node, segmentation) as reference:  # kept on the image's voxels
                    slicer.util.updateSegmentBinaryLabelmapFromArray(empty, segmentation, self._segment, reference)
        self.status.setText("Place a point to segment.")

    def new_object(self) -> None:
        self._clear_prompts()
        self._segment = None
        self.status.setText("Next object: place a point.")

    def shutdown(self) -> None:
        self._place(None)
        self._stop_worker()
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers = []
        shutil.rmtree(self._dir, ignore_errors=True)
