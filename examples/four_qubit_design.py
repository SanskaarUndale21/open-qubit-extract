"""The 4-qubit chip from github.com/SanskaarUndale21/four-qubit-transmon-chip
(linear chain Q1-Q2-Q3-Q4, half-wave coupling buses, one readout line per qubit),
rebuilt as a function so the examples can extract from it."""
from qiskit_metal import Dict, designs
from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket
from qiskit_metal.qlibrary.terminations.launchpad_wb import LaunchpadWirebond
from qiskit_metal.qlibrary.tlines.meandered import RouteMeander

QX = [-3.0, -1.0, 1.0, 3.0]                       # mm
BUS_LENGTHS_MM = {"bus12": 5.0, "bus23": 5.2, "bus34": 5.4}
TARGET_F01_GHZ = {"Q1": 4.8, "Q2": 5.0, "Q3": 5.2, "Q4": 5.4}


def build_design():
    design = designs.DesignPlanar()
    design.overwrite_enabled = True
    design.chips.main.size["size_x"] = "9mm"
    design.chips.main.size["size_y"] = "6mm"
    for i, x in enumerate(QX, start=1):
        p = {}
        if i > 1:
            p["a"] = dict(loc_W=+1, loc_H=+1)
        if i < 4:
            p["c"] = dict(loc_W=+1, loc_H=-1)
        p["d"] = dict(loc_W=-1, loc_H=-1)
        TransmonPocket(design, f"Q{i}", options=dict(pos_x=f"{x}mm", pos_y="-0.3mm",
                                                    orientation="90", connection_pads=p))
    for i, (name, L) in enumerate(BUS_LENGTHS_MM.items(), start=1):
        RouteMeander(design, name, options=Dict(
            total_length=f"{L}mm", fillet="90um",
            lead=Dict(start_straight="0.5mm", end_straight="0.5mm"),
            meander=Dict(spacing="150um", asymmetry="0um"),
            pin_inputs=Dict(start_pin=Dict(component=f"Q{i}", pin="c"),
                            end_pin=Dict(component=f"Q{i + 1}", pin="a"))))
    for i, (x, L) in enumerate(zip(QX, ["4.0mm", "4.15mm", "4.3mm", "4.45mm"]), 1):
        LaunchpadWirebond(design, f"LP{i}", options=dict(
            pos_x=f"{x + 0.6}mm", pos_y="-2.65mm", orientation="90",
            pad_width="200um", pad_height="200um", lead_length="50um"))
        RouteMeander(design, f"ro{i}", options=Dict(
            total_length=L, fillet="90um",
            lead=Dict(start_straight="0.3mm", end_straight="0.3mm"),
            meander=Dict(spacing="150um"),
            pin_inputs=Dict(start_pin=Dict(component=f"LP{i}", pin="tie"),
                            end_pin=Dict(component=f"Q{i}", pin="d"))))
    design.rebuild()
    return design
