"""Object models used by the tasks.

Each task imports its objects from their own modules. The NVIDIA-licensed
DrawerObject (``drawer.py``) is imported only by the drawer tasks, so the
other tasks never load it.
"""
