"""Old name of the launcher (kept so old desktop icons still work). Starts VLog Maker."""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VLog Maker.pyw"), run_name="__main__")
