"""Benchmark AOIs beyond ``infer_cities.CITY_AOIS``.

``oslo_x6`` is a ~41 km square (UTM 32N x 588-629 km, y 6640-6681 km) inside the
same source tile as ``oslo`` -- ~6x Oslo's pixels, 25 blocks per year -- so the
two differ in size only. It exists to show how memory scales, which Oslo is
too small to show.

``register()`` adds these to ``CITY_AOIS`` in place, so ``src/infer_s2.py``
(which imports that dict by name) can run them without being edited.
"""
EXTRA_AOIS = {
    "oslo_x6": (10.5725, 59.8774, 11.3303, 60.2562),
}


def register():
    from .model import REPO  # noqa: F401, I001  (src/ on sys.path, so first)
    from infer_cities import CITY_AOIS
    CITY_AOIS.update(EXTRA_AOIS)


def run_reference(argv):
    """``python -m inferenceengine.aois <infer_s2 args>`` with the AOIs registered."""
    import sys
    register()
    import infer_s2
    sys.argv = ["infer_s2.py", *argv]
    infer_s2.main()


if __name__ == "__main__":
    import sys
    run_reference(sys.argv[1:])
