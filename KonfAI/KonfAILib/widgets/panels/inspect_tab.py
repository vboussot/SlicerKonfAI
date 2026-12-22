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

"""The Inspect tab of the QA panel: KonfAI Scout reads a result the way a person would at a viewer and lists what
it finds, each finding one click away in the slice views.

It is the third check of the app's result, beside its evaluation and its uncertainty: ``konfai-apps inspect APP``,
where the app says the task. The inspector chosen in the tab is Scout's ``provider``: a heuristic, Scout's own model
(on this machine, or on the remote server), a cloud model under the user's login. A reference is given with the case
or left out."""

import html
import json
import os
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import qt
import slicer
from KonfAILib.logic.mrml import has_node_content, labelmap_of

if TYPE_CHECKING:
    from KonfAILib.widgets.panels.qa import KonfAIAppQAPanel

#: Who reads the result: the name shown, Scout's ``provider``, who receives the images when it is a cloud.
INSPECTORS = (
    ("Heuristic (no model)", "mock", None),
    ("Local model (a GPU of 24 GB)", "scout", None),
    ("Claude (your Claude Code login)", "claude-code", "Anthropic"),
    ("ChatGPT (Codex login)", "codex", "OpenAI"),
)
SCALAR = ["vtkMRMLScalarVolumeNode"]
LABELS = ["vtkMRMLSegmentationNode", "vtkMRMLLabelMapVolumeNode"]
#: Of each task: the names in the form of its two volumes, the nodes the second may be, and its references (a name,
#: the nodes it may be), in the order ``konfai-apps inspect`` takes them.
TASKS = {
    "segmentation": ("Image", "Result", LABELS, (("Reference", LABELS),)),
    "registration": ("Fixed image", "Moving image", SCALAR, (("Fixed labels", LABELS), ("Moving labels", LABELS))),
    "synthesis": ("Source image", "Synthetic image", SCALAR, (("Target", SCALAR),)),
}
#: How hard the inspector looks: Scout's depths, by the tool calls they allow and the effort they ask.
DEPTHS = (
    ("quick", "Quick: 10 looks, low effort"),
    ("standard", "Standard: 25 looks, high effort"),
    ("deep", "Deep: 40 looks, and each error re-read blind"),
)
SETTINGS = "KonfAI-Settings/Inspect/"


class InspectTab(qt.QWidget):
    def __init__(self, panel: "KonfAIAppQAPanel") -> None:
        super().__init__()
        self.panel = panel
        self.setObjectName("inspectTab")
        self._roi_id: str | None = None
        self._boxes: list[dict | None] = []
        self._report_path: Path | None = None
        self.form = qt.QFormLayout(self)
        self.task = "segmentation"  # the app's: on_app_changed

        self.first = self._selector("InspectFirst", SCALAR)
        self.second = self._selector("InspectSecond", LABELS)
        self.transform = self._selector("InspectTransform", ["vtkMRMLTransformNode"])
        self.transform.setToolTip("The transform that brings the moving image onto the fixed one")
        self.form.addRow("Image", self.first)
        self.form.addRow("Result", self.second)
        self.form.addRow("Transform", self.transform)
        self.references = [self._selector(f"InspectReference{i}", LABELS) for i in range(2)]
        for reference in self.references:
            reference.setToolTip("Optional: with it, what the result gets wrong is measured against it")
            self.form.addRow("Reference", reference)

        settings = qt.QSettings()
        self.inspector = qt.QComboBox()
        for name, _provider, _destination in INSPECTORS:
            self.inspector.addItem(name)
        self.inspector.setCurrentIndex(min(int(settings.value(SETTINGS + "Inspector", 0)), len(INSPECTORS) - 1))
        self.inspector.setToolTip(
            "The local model runs on this machine; Claude and ChatGPT read from it too, under your login"
        )
        self.form.addRow("Inspector", self.inspector)
        self.depth_choice = qt.QComboBox()
        for _depth, text in DEPTHS:
            self.depth_choice.addItem(text)
        self.depth_choice.setCurrentIndex(min(int(settings.value(SETTINGS + "Depth", 1)), len(DEPTHS) - 1))
        self.depth_choice.setToolTip(
            "How far a cloud model looks: deeper finds more, takes longer and costs more. "
            "The local model looks at the depth it was measured at; the heuristic has none."
        )
        self.form.addRow("Depth", self.depth_choice)
        self.inspector.currentIndexChanged.connect(self._on_inspector_changed)
        self._on_inspector_changed()

        self.verdict = qt.QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.setTextFormat(qt.Qt.RichText)  # the verdict in bold; what follows it is escaped: _say
        self.form.addRow(self.verdict)
        self.report_button = qt.QPushButton("Full report…")
        self.report_button.clicked.connect(self._open_report)
        self.report_button.hide()
        self.form.addRow(self.report_button)
        self.findings = qt.QTableWidget(0, 2)
        self.findings.setHorizontalHeaderLabels(["Severity", "Finding"])
        header = self.findings.horizontalHeader()
        header.setSectionResizeMode(0, qt.QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        header.sectionResized.connect(lambda *_: self.findings.resizeRowsToContents())
        self.findings.setWordWrap(True)
        self.findings.setTextElideMode(qt.Qt.ElideNone)
        self.findings.verticalHeader().setVisible(False)
        self.findings.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.findings.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.findings.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.findings.setToolTip("Select a finding to read its description and locate it in the slice views")
        self.findings.currentCellChanged.connect(lambda row, *_: self._show_finding(row))
        self.findings.hide()  # shown with a report that has findings
        self.form.addRow(self.findings)
        self.detail = qt.QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(qt.Qt.PlainText)
        self.detail.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.form.addRow(self.detail)
        self._on_task_changed(True)

    def _selector(self, key: str, node_types: list[str]):
        """A node selector kept in the parameter node: its change updates the run button as every selector's does."""
        selector = slicer.qMRMLNodeComboBox()
        selector.nodeTypes = node_types
        selector.addEnabled = selector.removeEnabled = selector.renameEnabled = False
        selector.noneEnabled = True
        selector.setMRMLScene(slicer.mrmlScene)
        selector.connect(
            "currentNodeChanged(vtkMRMLNode*)",
            lambda node: self.panel.set_parameter_node(key, node.GetID() if node is not None else None),
        )
        return selector

    def _on_task_changed(self, labelled: bool) -> None:
        """The form of ``self.task``; a segmentation node offered only for an app whose labels have values
        (``labelled``): one is exported under them."""

        def allowed(nodes: list[str]) -> list[str]:
            return [node for node in nodes if labelled or node != "vtkMRMLSegmentationNode"]

        first, second, types, references = TASKS[self.task]
        types = allowed(types)
        references = tuple((name, allowed(nodes)) for name, nodes in references)
        self.form.labelForField(self.first).setText(first)
        self.form.labelForField(self.second).setText(second)
        if list(self.second.nodeTypes) != types:
            self.second.nodeTypes = types
        for selector, reference in zip(self.references, [*references, None]):
            selector.setVisible(reference is not None)
            self.form.labelForField(selector).setVisible(reference is not None)
            if reference is not None:
                self.form.labelForField(selector).setText(f"{reference[0]} (optional)")
                if list(selector.nodeTypes) != reference[1]:
                    selector.nodeTypes = reference[1]
        registration = self.task == "registration"
        self.transform.setVisible(registration)
        self.form.labelForField(self.transform).setVisible(registration)

    def _on_inspector_changed(self) -> None:
        # a depth is how far a cloud model looks: Scout's own looks as it was measured, the heuristic at one lead
        self.depth_choice.setEnabled(INSPECTORS[self.inspector.currentIndex][2] is not None)

    def on_app_changed(self, app) -> bool:
        """The form of the app's task; whether Scout inspects a result of this app at all."""
        task = (app.get_task() or "").lower()
        if task in TASKS:
            self.task = task
            self._on_task_changed(bool(app.get_terminology()))
        self._show(None)  # a report is of the app it was asked of
        return task in TASKS

    def prefill(self) -> None:
        """What the app has just run on, unless the user chose otherwise."""
        for selector, key in ((self.first, "InputVolume"), (self.second, "OutputVolume")):
            node = self.panel.get_parameter_node(key)
            if selector.currentNode() is None and node is not None and node.GetClassName() in selector.nodeTypes:
                selector.setCurrentNode(node)

    def inputs_ok(self) -> bool:
        needed = [self.second.currentNode()]
        if self.task == "registration":
            needed.append(self.transform.currentNode())
        return has_node_content(self.first.currentNode()) and all(node is not None for node in needed)

    def run(self, remote_server, devices: list[str]) -> None:
        """Export the case, have Scout inspect it as a result of the app, show its report."""
        name, provider, destination = INSPECTORS[self.inspector.currentIndex]
        environment = qt.QProcessEnvironment.systemEnvironment()
        # where the Codex CLI and a tool installed by uv (the local model's server) live
        path = os.pathsep.join((environment.value("PATH") or os.defpath, str(Path.home() / ".local" / "bin")))
        environment.insert("PATH", path)
        chosen = [selector.currentNode() for selector in self.references[: len(TASKS[self.task][3])]]
        # the references are read in their order: one given after one left out would be taken for the other
        references = list(takewhile(lambda node: node is not None, chosen))
        if len(references) < sum(node is not None for node in chosen):
            return self._stop(f'Give "{TASKS[self.task][3][len(references)][0]}" too: it comes first.')
        if destination and not slicer.util.confirmOkCancelDisplay(
            f"Scout will send views of this case to {destination} for inspection.\n\n"
            "Do not continue with data you are not allowed to share.",
            windowTitle="Images leave this machine",
        ):
            return self._stop("Inspection cancelled.")
        settings = qt.QSettings()
        settings.setValue(SETTINGS + "Inspector", self.inspector.currentIndex)
        settings.setValue(SETTINGS + "Depth", self.depth_choice.currentIndex)
        self._show(None)
        self._say(f"Preparing inspection with {name}…")

        task = self.task
        depth = DEPTHS[self.depth_choice.currentIndex][0] if destination else "standard"
        work = self.panel._work_dir
        first, second = self.first.currentNode(), self.second.currentNode()
        nodes = [first, second, *references]
        app = self.panel.template.ui.appComboBox.currentData
        files = [f"{i}.mha" for i in range(len(nodes))]
        for index, (node, file) in enumerate(zip(nodes, files)):
            # a registration's moving labels lie on the moving image, before it is brought onto the fixed one
            self._export(node, second if task == "registration" and index == 3 else first, work / file, app)
        run, given = files[:2], files[2:]
        if task == "registration":  # the transform as ITK writes it: Scout samples it on the fixed grid
            slicer.util.saveNode(self.transform.currentNode(), str(work / "transform.h5"))
            run.append("transform.h5")
        # what the app read then what it wrote, and the references
        args = ["inspect", app.get_name(), "-o", "Inspect"]
        args += [arg for file in run for arg in ("-i", file)] + [arg for file in given for arg in ("--gt", file)]
        args += ["--provider", provider, "--depth", depth]
        args += ["--allow-cloud-images"] if destination else []
        args += ["--gpu", *devices] if devices else []
        # a cloud model reads from this machine, under the user's login: a server lends its GPU, not its accounts
        args += remote_server.cli_args() if remote_server is not None and not destination else []
        self.panel._update_logs(f"[KonfAI] Inspection of a {task} by: {name}.", False)
        report = work / "Inspect" / "P000" / "report.json"  # konfai-apps names the one case by its position

        def on_end() -> None:
            if not report.is_file():
                return self._stop("Scout did not produce a report. See the module log for details.")
            self._show(json.loads(report.read_text()), report.with_suffix(".md"))

        self._say(f"Inspecting with {name}…")
        self.panel.process.run("konfai-apps", work, args, on_end, environment=environment)

    def _export(self, node, image, path, app) -> None:
        """A volume or a label map as it is; a segmentation as a label map on ``image``'s grid (Scout views a case on
        one grid), its segments under the app's label values: a structure of the result and of its reference then
        share a value."""
        if not node.IsA("vtkMRMLSegmentationNode"):
            return self.panel._write_volume(node, path)
        labelmap = labelmap_of(node, app, image)
        try:
            self.panel._write_volume(labelmap, path)
        finally:
            slicer.mrmlScene.RemoveNode(labelmap)

    def _say(self, text: str, verdict: str = "") -> None:
        """The line above the findings: what the tab is doing, or the verdict in bold before its summary. What an
        inspector wrote is shown as text, never read as markup."""
        self.verdict.setText((f"<b>{html.escape(verdict)}.</b> " if verdict else "") + html.escape(text))

    def _stop(self, message: str) -> None:
        self._say(message)
        self.panel._update_logs(message, False)
        self.panel.set_running(False)

    def _show(self, report: dict | None, report_path: Path | None = None) -> None:
        """The verdict and one row a finding; ``None`` empties the tab."""
        self.findings.setRowCount(0)
        self.findings.hide()
        self.detail.clear()
        self._report_path = report_path
        self.report_button.setVisible(report_path is not None and report_path.is_file())
        self._boxes = []
        if self._roi_id and (roi := slicer.mrmlScene.GetNodeByID(self._roi_id)):  # the last report's box goes with it
            slicer.mrmlScene.RemoveNode(roi)
        self._roi_id = None
        self._say("")
        if report is None:
            return
        if report.get("error"):
            self._say(f"The inspection stopped: {report['error']}")
        elif conclusion := report.get("conclusion"):
            self._say(conclusion["summary"], conclusion["verdict"].replace("_", " ").capitalize())
        for observation in report.get("observations", []):
            row = self.findings.rowCount
            self.findings.insertRow(row)
            kind = observation["kind"]
            cells = (
                observation["severity"] if kind != "measured_property" else "measure",
                observation["defect"].replace("_", " ") + (" (suspected)" if kind == "suspected_error" else ""),
            )
            for column, text in enumerate(cells):
                item = qt.QTableWidgetItem(text)
                item.setData(qt.Qt.UserRole, observation["description"])
                self.findings.setItem(row, column, item)
            self._boxes.append(observation.get("box_mm"))
        self.findings.setVisible(self.findings.rowCount > 0)
        self.findings.resizeRowsToContents()

    def _open_report(self) -> None:
        path = self._report_path
        if path is None:
            return
        try:
            markdown = path.read_text(encoding="utf-8")
        except OSError:
            qt.QMessageBox.information(self, "Scout report", "This inspection's report file is no longer available.")
            return

        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Scout report")
        dialog.resize(820, 650)
        browser = qt.QTextBrowser(dialog)
        browser.setOpenLinks(False)
        browser.document.setBaseUrl(qt.QUrl.fromLocalFile(str(path)))
        browser.document.setMarkdown(markdown, qt.QTextDocument.MarkdownDialectGitHub | qt.QTextDocument.MarkdownNoHTML)
        layout = qt.QVBoxLayout(dialog)
        layout.addWidget(browser)
        dialog.exec_()

    def _show_finding(self, row: int) -> None:
        item = self.findings.item(row, 1) if row >= 0 else None
        self.detail.setText(item.data(qt.Qt.UserRole) if item is not None else "")
        if item is not None:
            self._go_to(row)

    def _go_to(self, row: int) -> None:
        """The slice views on the finding, its box drawn. Scout speaks LPS millimetres, the scene RAS."""
        box = self._boxes[row] if 0 <= row < len(self._boxes) else None
        if box is None:
            return
        low, high = np.array(box["min"]), np.array(box["max"])
        center = (low + high) / 2 * (-1, -1, 1)
        roi = slicer.mrmlScene.GetNodeByID(self._roi_id) if self._roi_id else None
        if roi is None:
            roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "Scout finding")
            roi.SetLocked(True)
            display = roi.GetDisplayNode()
            display.SetFillVisibility(False)  # an outline: the place is to be looked at, not covered
            display.SetFillOpacity(0)
            display.SetHandlesInteractive(False)
            display.SetPropertiesLabelVisibility(False)
            self._roi_id = roi.GetID()
        roi.SetCenter(*center)
        roi.SetSize(*(high - low))
        slicer.modules.markups.logic().JumpSlicesToLocation(*center, True)
