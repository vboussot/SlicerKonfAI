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

"""MRML node predicates and helpers."""


def has_node_content(node) -> bool:
    if not node:
        return False

    if node.IsA("vtkMRMLVolumeNode") or node.IsA("vtkMRMLLabelMapVolumeNode"):
        return bool(node.GetImageData())

    if node.IsA("vtkMRMLSegmentationNode"):
        seg = node.GetSegmentation()
        return seg is not None and seg.GetNumberOfSegments() > 0

    return False


def terminology_table(app):
    """The app's terminology as a color table, one node an app: a label's value, its name and its color. Slicer numbers
    a segmentation's segments in their order when it exports them; through this table each keeps the value the app
    gives its name, whatever the order, and a segment the app does not name takes a value past the app's. None for
    an app that declares no terminology."""
    import qt
    import slicer

    terminology = app.get_terminology()
    if not terminology:
        return None
    name = f"{app.get_name()} labels"
    table = slicer.util.getFirstNodeByClassByName("vtkMRMLColorTableNode", name)
    if table is None:
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", name)
        table.SetHideFromEditors(False)  # the export's color table selector lists no hidden node
    # filled at each call: an app updated since holds other labels than the table the scene kept
    table.SetTypeToUser()
    table.SetNumberOfColors(max(terminology) + 1)
    for value in range(table.GetNumberOfColors()):
        table.SetColor(value, "", 0, 0, 0, 0)
    for value, entry in terminology.items():
        color = qt.QColor(entry.color)
        table.SetColor(value, entry.name, color.redF(), color.greenF(), color.blueF(), 1)
    return table


def labelmap_of(segmentation_node, app, reference=None):
    """A new label map node of a segmentation, its segments under the values the app's terminology gives their names
    (:func:`terminology_table`), on ``reference``'s grid or the segmentation's own. Slicer's own export numbers the
    segments in their order: a file written from it would not hold the app's labels. The caller removes the node.

    Refused when no segment is named as one of the app's labels (a reference loaded with its own names): every one
    would take a value past the app's."""
    import slicer
    import vtk

    table = terminology_table(app)
    segmentation = segmentation_node.GetSegmentation()
    names = [segmentation.GetNthSegment(i).GetName() for i in range(segmentation.GetNumberOfSegments())]
    if table is not None and not any(table.GetColorIndexByName(name) >= 0 for name in names):
        raise ValueError(
            f"No segment of '{segmentation_node.GetName()}' ({', '.join(names)}) is named as a label of the app. "
            f"Name them as the app does (the color table '{table.GetName()}'), or give a label map."
        )
    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", segmentation_node.GetName() + "_labels")
    ids = vtk.vtkStringArray()
    segmentation.GetSegmentIDs(ids)
    whole = slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY
    # ponytail: an app without a terminology has no values to keep, its segments go 1..N in their order
    slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(
        segmentation_node, ids, labelmap, reference, whole, table
    )
    return labelmap
