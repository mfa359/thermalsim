"""A fan-cooled aluminium box: one board, a processor under a heatsink, a regulator.

Run from the project folder:  python examples/fan_cooled_box.py
Writes fan_cooled_box.vtk next to this script (open it in ParaView).
"""

from pathlib import Path

from thermalsim import MM, PCB, Block, Component, CopperLayer, Fan, FanCurve, FinBank, Heatsink, Project


def build() -> Project:
    box = Project((160 * MM, 120 * MM, 50 * MM), ambient_c=40.0, max_cell=5 * MM)
    box.add_cabinet_walls(2 * MM)

    board = box.add(PCB(
        "board", (20 * MM, 15 * MM, 8 * MM), (120 * MM, 90 * MM, 1.6 * MM), "fr4",
        copper=(CopperLayer(0.8, 35e-6), CopperLayer(0.9, 35e-6),
                CopperLayer(0.9, 35e-6), CopperLayer(0.6, 35e-6)),
    ))

    cpu = Component("cpu", (0, 0, 0), (25 * MM, 25 * MM, 2.5 * MM), "mold_compound",
                    power=12.0, theta_jc=0.8, theta_jb=8.0)
    box.add(cpu.place_on(board, 45 * MM, 45 * MM))

    pad = Block("tim_pad", (0, 0, 0), (25 * MM, 25 * MM, 0.3 * MM), "tim", priority=45)
    box.add(pad.place_on(cpu, 45 * MM, 45 * MM))

    sink = Heatsink("heatsink", (0, 0, 0), (40 * MM, 40 * MM, 4 * MM), "aluminum_6061",
                    fins=FinBank(n_fins=12, thickness=1 * MM, height=20 * MM,
                                 spacing_axis="y", flow_fraction=0.5))
    box.add(sink.place_on(pad, 37.5 * MM, 37.5 * MM))

    regulator = Component("regulator", (0, 0, 0), (10 * MM, 10 * MM, 1.5 * MM), "mold_compound",
                          power=2.0, theta_jc=10.0, theta_jb=15.0)
    box.add(regulator.place_on(board, 100 * MM, 60 * MM))

    box.add(Fan("fan", FanCurve(p0=45.0, qmax=0.006), axis="+x", system_k=8.0e5))
    return box


if __name__ == "__main__":
    model = build()
    print(model.solve(air="enclosure").summary())
    out = Path(__file__).with_suffix(".vtk")
    model.write_vtk(str(out))
    print(f"\nWrote {out}")
